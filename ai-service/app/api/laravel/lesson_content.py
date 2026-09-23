"""Build Laravel-shaped lesson content from confirmed topic + chunk snapshots.

Replaces the old filler-template path. Lessons must teach the confirmed
curriculum topic and every required subtopic, using ranked lecturer chunks as
evidence and supplementary explanation only when materials are thin.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import structlog

from app.course_intelligence.outline import (
    is_low_information_text,
    looks_like_document_metadata,
)
from app.course_intelligence.vocabulary import merge_key
from app.jobs.worker import JobFailure
from app.providers.generation import (
    GenerationProvider,
    GenerationRequest,
    get_generation_provider,
)
from app.retrieval.evidence import query_terms

logger = structlog.get_logger(__name__)

_FILLER_PHRASES = (
    "read the definition",
    "study the explanation",
    "check the example",
    "a concrete case that illustrates",
    "this section explains",
    "welcome to “",
    'welcome to "',
    "is the curriculum topic covered by this lesson",
    "compare it with examples in your materials",
)

_MIN_BODY_CHARS = 80
_MAX_EVIDENCE_CHUNKS = 12
_EXCERPT_LIMIT = 500

_TEACHING_MARKERS = re.compile(
    r"\b(is|are|means|because|for example|such as|includes|consists|"
    r"important|difference|relationship|defined|types?|linear|non[- ]linear)\b",
    re.IGNORECASE,
)


@dataclass
class LessonTopicContext:
    """Confirmed curriculum structure the lesson must teach."""

    title: str
    summary: str = ""
    subtopics: list[str] = field(default_factory=list)
    topic_uuid: str = ""
    course_map_version: str = ""
    course_map_uuid: str = ""


@dataclass
class RankedChunk:
    """One snapshot chunk after low-info filtering and relevance ranking."""

    chunk_uuid: str
    text: str
    heading: str = ""
    page_number: Any = None
    slide_number: Any = None
    section: Any = None
    score: float = 0.0
    low_info: bool = False

    def as_ref(self) -> dict[str, Any]:
        return {
            "chunk_uuid": self.chunk_uuid,
            "page_number": self.page_number,
            "slide_number": self.slide_number,
            "section": self.section,
        }


def _subtopics_from_topic(topic: dict[str, Any]) -> list[str]:
    """Normalize Laravel/topic payloads into a flat required-subtopic list."""
    found: list[str] = []
    seen: set[str] = set()

    def add(value: Any) -> None:
        if isinstance(value, dict):
            title = str(value.get("title") or value.get("name") or "").strip()
            if title:
                add(title)
            for child in value.get("subtopics") or value.get("children") or []:
                add(child)
            return
        text = str(value or "").strip()
        if not text:
            return
        key = merge_key(text)
        if not key or key in seen:
            return
        if looks_like_document_metadata(text):
            return
        seen.add(key)
        found.append(text)

    for key in ("subtopics", "sub_topics", "children"):
        raw = topic.get(key)
        if isinstance(raw, list):
            for item in raw:
                add(item)

    return found


def build_topic_context(payload: dict[str, Any]) -> LessonTopicContext:
    topic = payload.get("topic") if isinstance(payload.get("topic"), dict) else {}
    course_map = (
        payload.get("course_map") if isinstance(payload.get("course_map"), dict) else {}
    )
    title = str(topic.get("title") or "").strip()
    return LessonTopicContext(
        title=title,
        summary=str(topic.get("summary") or "").strip(),
        subtopics=_subtopics_from_topic(topic),
        topic_uuid=str(topic.get("uuid") or "").strip(),
        course_map_version=str(
            course_map.get("version") or course_map.get("map_version") or ""
        ).strip(),
        course_map_uuid=str(course_map.get("uuid") or "").strip(),
    )


def _chunk_rows(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    raw = snapshot.get("chunks") if isinstance(snapshot.get("chunks"), list) else []
    rows: list[dict[str, Any]] = []
    for row in raw:
        if not isinstance(row, dict):
            continue
        uuid = str(row.get("chunk_uuid") or "").strip()
        if not uuid:
            continue
        rows.append(row)
    return rows


def _chunk_text(row: dict[str, Any]) -> str:
    return str(row.get("text") or row.get("excerpt") or "").strip()


def _relevance_score(text: str, heading: str, queries: list[str]) -> float:
    haystack = f"{heading}\n{text}".lower()
    if not haystack.strip():
        return 0.0
    score = 0.0
    for query in queries:
        terms = [t for t in query_terms(query) if len(t) > 2]
        if not terms:
            continue
        hits = sum(1 for term in terms if term in haystack)
        score += hits / max(len(terms), 1)
    if _TEACHING_MARKERS.search(text):
        score += 0.75
    # Prefer body length that can actually teach.
    words = len(text.split())
    if words >= 40:
        score += 0.5
    elif words >= 20:
        score += 0.25
    if is_low_information_text(text) or looks_like_document_metadata(heading or text[:80]):
        score -= 2.0
    return score


def rank_lesson_chunks(
    rows: list[dict[str, Any]],
    topic: LessonTopicContext,
    *,
    limit: int = _MAX_EVIDENCE_CHUNKS,
) -> list[RankedChunk]:
    """Filter header/boilerplate chunks and rank substantive teaching evidence."""
    queries = [topic.title, *topic.subtopics]
    ranked: list[RankedChunk] = []
    seen_text: set[str] = set()

    for row in rows:
        uuid = str(row.get("chunk_uuid") or "").strip()
        text = _chunk_text(row)
        heading = str(row.get("heading") or row.get("section") or "").strip()
        low_info = is_low_information_text(text) or looks_like_document_metadata(
            heading or text[:120]
        )
        # Deduplicate repeated slide headers / footers.
        fingerprint = merge_key(text[:240] if text else heading)
        if fingerprint and fingerprint in seen_text:
            continue
        if fingerprint:
            seen_text.add(fingerprint)

        score = _relevance_score(text, heading, queries)
        ranked.append(
            RankedChunk(
                chunk_uuid=uuid,
                text=text,
                heading=heading,
                page_number=row.get("page_number"),
                slide_number=row.get("slide_number"),
                section=row.get("section"),
                score=score,
                low_info=low_info,
            )
        )

    # Teaching evidence first; low-info headers kept only if nothing else exists.
    substantive = [c for c in ranked if not c.low_info and c.score > 0]
    substantive.sort(key=lambda c: c.score, reverse=True)
    if substantive:
        return substantive[:limit]

    # Last resort: keep highest-scoring non-empty chunks even if thin.
    fallback = [c for c in ranked if c.text.strip()]
    fallback.sort(key=lambda c: c.score, reverse=True)
    return fallback[:limit]


def _excerpt(text: str, limit: int = _EXCERPT_LIMIT) -> str:
    cleaned = " ".join(text.split()).strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3].rstrip() + "..."


def _allowed_uuids(chunks: list[RankedChunk]) -> set[str]:
    return {c.chunk_uuid for c in chunks}


def _parse_json_object(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return data if isinstance(data, dict) else None


def _prompt_for(topic: LessonTopicContext, evidence: list[RankedChunk]) -> str:
    evidence_lines = []
    for chunk in evidence:
        evidence_lines.append(
            f"- chunk_uuid={chunk.chunk_uuid}\n"
            f"  heading: {chunk.heading or '(none)'}\n"
            f"  text: {_excerpt(chunk.text, 420)}"
        )
    subtopics = topic.subtopics or ["(cover the core ideas of the topic)"]
    return f"""You are writing a student lesson for a confirmed course-map topic.

Topic title: {topic.title}
Topic summary: {topic.summary or '(none)'}
Required subtopics (cover ALL of them):
{chr(10).join(f'- {s}' for s in subtopics)}
Course map version: {topic.course_map_version or '(unknown)'}
Course map uuid: {topic.course_map_uuid or '(unknown)'}

Evidence chunks (cite ONLY these chunk_uuid values; never invent UUIDs):
{chr(10).join(evidence_lines) if evidence_lines else '(no lecturer chunks — use supplementary grounding)'}

Return ONLY valid JSON with this shape:
{{
  "title": "Lesson: ...",
  "objective": "...",
  "estimated_minutes": 12,
  "warnings": [],
  "blocks": [
    {{
      "external_block_id": "lesson-block-1",
      "block_type": "introduction|learning_objective|definition|explanation|example|key_point|summary|reflection",
      "sequence": 1,
      "title": "...",
      "body": "substantive teaching text",
      "estimated_seconds": 60,
      "grounding_type": "course_grounded|mixed|supplementary",
      "source_refs": [{{"chunk_uuid": "real-uuid-from-evidence"}}]
    }}
  ]
}}

Rules:
- Teach like a tutor in simple student-friendly language.
- Cover the topic and EVERY required subtopic.
- Progress: introduce → define → explain → examples → connections → summary/check.
- Never use placeholder filler such as "Read the definition", "Study the explanation",
  or "A concrete case that illustrates...".
- course_grounded / mixed blocks must cite real evidence chunk_uuids that actually
  support the claim. Do not cite header-only chunks as if they explained content.
- supplementary blocks may have empty source_refs when materials are thin.
- Never invent chunk UUIDs. Never return null chunk_uuid.
"""


def _generate_with_provider(
    topic: LessonTopicContext,
    evidence: list[RankedChunk],
    provider: GenerationProvider,
) -> dict[str, Any] | None:
    if not provider.is_configured:
        return None
    sources = [
        f"[{c.chunk_uuid}] {c.heading}\n{_excerpt(c.text)}" for c in evidence
    ]
    result = provider.generate(
        GenerationRequest(
            instructions=_prompt_for(topic, evidence),
            sources=sources,
            max_output_tokens=3500,
            temperature=0.2,
        )
    )
    if result.is_empty:
        return None
    return _parse_json_object(result.text)


def _best_chunks_for(query: str, evidence: list[RankedChunk], limit: int = 2) -> list[RankedChunk]:
    scored = sorted(
        evidence,
        key=lambda c: _relevance_score(c.text, c.heading, [query]),
        reverse=True,
    )
    return [c for c in scored if not c.low_info and c.text.strip()][:limit]


def _compose_from_evidence(
    topic: LessonTopicContext,
    evidence: list[RankedChunk],
    warnings: list[str],
) -> dict[str, Any]:
    """Build substantive blocks from ranked chunks when no LLM output is available.

    This is not the banned filler template path: every teaching block quotes or
    paraphrases real evidence, or is explicitly supplementary.
    """
    blocks: list[dict[str, Any]] = []
    sequence = 1

    def add(
        block_type: str,
        title: str,
        body: str,
        grounding: str,
        refs: list[RankedChunk],
        seconds: int,
    ) -> None:
        nonlocal sequence
        source_refs = [c.as_ref() for c in refs] if grounding != "supplementary" else []
        blocks.append(
            {
                "external_block_id": f"lesson-block-{sequence}",
                "block_type": block_type,
                "sequence": sequence,
                "title": title,
                "body": body.strip(),
                "estimated_seconds": seconds,
                "grounding_type": grounding,
                "source_refs": source_refs,
                "metadata": {},
            }
        )
        sequence += 1

    add(
        "introduction",
        "Welcome",
        (
            f"In this lesson you will learn about {topic.title}. "
            + (
                f"{topic.summary} "
                if topic.summary
                else "We start with the core idea, then work through each required subtopic. "
            )
            + "By the end you should be able to explain the concepts in your own words."
        ),
        "supplementary",
        [],
        50,
    )

    objectives = topic.subtopics or [
        f"Explain what {topic.title} means",
        f"Give examples related to {topic.title}",
    ]
    add(
        "learning_objective",
        "Objectives",
        "By the end of this lesson you should be able to:\n"
        + "\n".join(f"- {item}" for item in objectives),
        "supplementary",
        [],
        45,
    )

    overview_chunks = _best_chunks_for(topic.title, evidence, limit=2)
    if overview_chunks:
        body = (
            f"{topic.title} is a foundational idea in this course. "
            f"From your materials:\n\n{_excerpt(overview_chunks[0].text)}"
        )
        if len(overview_chunks) > 1:
            body += f"\n\nAlso note:\n{_excerpt(overview_chunks[1].text)}"
        add("definition", "Definition", body, "course_grounded", overview_chunks, 70)
    else:
        add(
            "definition",
            "Definition",
            (
                f"{topic.title} organises how information is stored and accessed so "
                f"programs can solve problems efficiently. Think of it as choosing "
                f"the right container for your data before you write the steps that "
                f"process it."
            ),
            "supplementary",
            [],
            70,
        )
        warnings.append("definition_used_supplementary_explanation")

    for subtopic in topic.subtopics:
        chunks = _best_chunks_for(subtopic, evidence, limit=2)
        if chunks:
            body = (
                f"{subtopic}.\n\n"
                f"{_excerpt(chunks[0].text)}"
            )
            if len(chunks) > 1 and chunks[1].chunk_uuid != chunks[0].chunk_uuid:
                body += f"\n\n{_excerpt(chunks[1].text)}"
            grounding = "course_grounded"
            refs = chunks
        else:
            body = (
                f"{subtopic}. This idea belongs in the confirmed outline for "
                f"{topic.title}. When lecturer notes are thin here, remember the "
                f"goal: understand how this subtopic connects to the broader topic "
                f"and to related examples you already know from the course."
            )
            grounding = "supplementary"
            refs = []
            warnings.append(f"supplementary_subtopic:{subtopic}")
        add("explanation", subtopic[:80], body, grounding, refs, 75)

    example_chunks = []
    for query in (topic.subtopics[:1] or [topic.title]):
        example_chunks.extend(_best_chunks_for(query, evidence, limit=2))
    # Prefer chunks that look like examples.
    example_like = [
        c
        for c in evidence
        if re.search(r"\b(for example|such as|e\.g\.|array|list|stack|queue|tree|graph)\b", c.text, re.I)
        and not c.low_info
    ]
    chosen = (example_like or example_chunks)[:2]
    if chosen:
        add(
            "example",
            "Example",
            "A useful way to see this in practice:\n\n"
            + "\n\n".join(_excerpt(c.text) for c in chosen),
            "mixed" if len(chosen) == 1 else "course_grounded",
            chosen,
            70,
        )
    else:
        add(
            "example",
            "Example",
            (
                f"For {topic.title}, compare a simple linear structure (like a list you "
                f"walk from start to end) with a non-linear one (like a tree of folders). "
                f"The same information can be organised differently depending on how you "
                f"need to search, insert, or relate items."
            ),
            "supplementary",
            [],
            70,
        )

    add(
        "key_point",
        "Key connections",
        (
            f"Keep these links in mind for {topic.title}: concepts build from a clear "
            f"definition, why the idea matters, how it relates to algorithms or nearby "
            f"topics, and how examples make the differences concrete."
        ),
        "supplementary",
        [],
        55,
    )

    covered = topic.subtopics or [topic.title]
    add(
        "summary",
        "Summary",
        "You covered:\n"
        + "\n".join(f"- {item}" for item in covered)
        + f"\n\nTry explaining {topic.title} out loud in two minutes without looking "
        f"at your notes. If a subtopic feels unclear, revisit that section first.",
        "supplementary",
        [],
        50,
    )

    estimated_minutes = max(8, round(sum(b["estimated_seconds"] for b in blocks) / 60))
    return {
        "title": f"Lesson: {topic.title}",
        "objective": (
            f"Understand and apply the core ideas of {topic.title}, including "
            f"every required subtopic from the confirmed course map."
        ),
        "estimated_minutes": estimated_minutes,
        "warnings": warnings[:8],
        "is_demo": False,
        "blocks": blocks,
    }


def _token_overlap(a: str, b: str) -> float:
    left = {t for t in query_terms(a) if len(t) > 2}
    right = {t for t in query_terms(b) if len(t) > 2}
    if not left or not right:
        return 0.0
    return len(left & right) / len(left)


def _chunk_supports_body(body: str, chunk: RankedChunk) -> bool:
    """Semantic support: shared content terms, not mere topic-name overlap on a header."""
    if chunk.low_info or is_low_information_text(chunk.text):
        return False
    if len(chunk.text.split()) < 12 and not _TEACHING_MARKERS.search(chunk.text):
        return False
    return _token_overlap(body, chunk.text) >= 0.15 or _token_overlap(
        body, f"{chunk.heading} {chunk.text}"
    ) >= 0.2


def validate_lesson_content(
    result: dict[str, Any],
    topic: LessonTopicContext,
    evidence: list[RankedChunk],
) -> list[str]:
    """Return validation failure reasons; empty list means the lesson may ship."""
    failures: list[str] = []
    if looks_like_document_metadata(topic.title):
        failures.append("topic_title_is_metadata")

    blocks = result.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        return ["missing_blocks"]

    allowed = _allowed_uuids(evidence)
    evidence_by_uuid = {c.chunk_uuid: c for c in evidence}
    bodies = " ".join(str(b.get("body") or "") for b in blocks if isinstance(b, dict))
    titles = " ".join(str(b.get("title") or "") for b in blocks if isinstance(b, dict))
    corpus = f"{bodies} {titles}".lower()

    for subtopic in topic.subtopics:
        key = merge_key(subtopic)
        tokens = [t for t in query_terms(subtopic) if len(t) > 2]
        if key and key in merge_key(corpus):
            continue
        if tokens and sum(1 for t in tokens if t in corpus) >= max(1, len(tokens) // 2):
            continue
        failures.append(f"missing_subtopic_coverage:{subtopic}")

    cited_everywhere: str | None = None
    grounded_refs: list[str] = []

    for index, block in enumerate(blocks, start=1):
        if not isinstance(block, dict):
            failures.append(f"block_{index}_not_object")
            continue
        body = str(block.get("body") or "").strip()
        lower = body.lower()
        if len(body) < _MIN_BODY_CHARS:
            failures.append(f"block_{index}_too_thin")
        for phrase in _FILLER_PHRASES:
            if phrase in lower:
                failures.append(f"block_{index}_filler:{phrase}")
                break

        grounding = str(block.get("grounding_type") or "").strip()
        refs = block.get("source_refs") if isinstance(block.get("source_refs"), list) else []
        uuids: list[str] = []
        for ref in refs:
            if not isinstance(ref, dict):
                failures.append(f"block_{index}_invalid_ref")
                continue
            uuid = ref.get("chunk_uuid")
            if uuid is None or str(uuid).strip() == "" or str(uuid).lower() == "null":
                failures.append(f"block_{index}_null_chunk_uuid")
                continue
            uuid_s = str(uuid).strip()
            if uuid_s not in allowed:
                failures.append(f"block_{index}_unknown_chunk_uuid")
                continue
            uuids.append(uuid_s)

        if grounding in {"course_grounded", "mixed"}:
            if not uuids:
                failures.append(f"block_{index}_grounded_without_refs")
            else:
                grounded_refs.extend(uuids)
                if not any(
                    _chunk_supports_body(body, evidence_by_uuid[u])
                    for u in uuids
                    if u in evidence_by_uuid
                ):
                    failures.append(f"block_{index}_false_grounding")
        elif grounding == "supplementary":
            # Empty refs are fine; drop any accidental refs rather than failing.
            pass
        else:
            failures.append(f"block_{index}_bad_grounding_type")

    if grounded_refs:
        unique = set(grounded_refs)
        if len(unique) == 1 and len(grounded_refs) >= 4:
            cited_everywhere = next(iter(unique))
            chunk = evidence_by_uuid.get(cited_everywhere)
            if chunk and chunk.low_info:
                failures.append("repeated_header_chunk_citation")

    types = [str(b.get("block_type") or "") for b in blocks if isinstance(b, dict)]
    if types and types[0] not in {"introduction", "learning_objective", "definition"}:
        failures.append("weak_progression_start")
    if types and types[-1] not in {"summary", "reflection", "key_point"}:
        failures.append("weak_progression_end")

    return failures


def _normalize_result(
    result: dict[str, Any],
    topic: LessonTopicContext,
    warnings: list[str],
) -> dict[str, Any]:
    blocks_in = result.get("blocks") if isinstance(result.get("blocks"), list) else []
    blocks: list[dict[str, Any]] = []
    for index, block in enumerate(blocks_in, start=1):
        if not isinstance(block, dict):
            continue
        grounding = str(block.get("grounding_type") or "supplementary").strip()
        refs_in = block.get("source_refs") if isinstance(block.get("source_refs"), list) else []
        refs: list[dict[str, Any]] = []
        if grounding != "supplementary":
            for ref in refs_in:
                if not isinstance(ref, dict):
                    continue
                uuid = str(ref.get("chunk_uuid") or "").strip()
                if not uuid or uuid.lower() == "null":
                    continue
                refs.append(
                    {
                        "chunk_uuid": uuid,
                        "page_number": ref.get("page_number"),
                        "slide_number": ref.get("slide_number"),
                        "section": ref.get("section"),
                    }
                )
        blocks.append(
            {
                "external_block_id": str(
                    block.get("external_block_id") or f"lesson-block-{index}"
                ),
                "block_type": str(block.get("block_type") or "explanation"),
                "sequence": int(block.get("sequence") or index),
                "title": str(block.get("title") or f"Part {index}"),
                "body": str(block.get("body") or "").strip(),
                "estimated_seconds": int(block.get("estimated_seconds") or (45 + index * 10)),
                "grounding_type": grounding,
                "source_refs": refs,
                "metadata": block.get("metadata")
                if isinstance(block.get("metadata"), dict)
                else {},
            }
        )

    estimated = result.get("estimated_minutes")
    if not isinstance(estimated, int) or estimated < 1:
        estimated = max(8, round(sum(b["estimated_seconds"] for b in blocks) / 60))

    out_warnings = list(warnings)
    raw_warnings = result.get("warnings")
    if isinstance(raw_warnings, list):
        out_warnings.extend(str(w) for w in raw_warnings if w)

    return {
        "title": str(result.get("title") or f"Lesson: {topic.title}"),
        "objective": str(
            result.get("objective")
            or f"Understand and apply the core ideas of {topic.title}."
        ),
        "estimated_minutes": estimated,
        "warnings": out_warnings[:8],
        "is_demo": False,
        "blocks": blocks,
    }


def generate_laravel_lesson_content(
    job: Any,
    *,
    provider: GenerationProvider | None = None,
) -> dict[str, Any]:
    payload = job.payload if isinstance(job.payload, dict) else {}
    topic = build_topic_context(payload)
    if not topic.title:
        raise JobFailure(
            code="invalid_payload",
            detail="topic.title is required",
            retryable=False,
        )
    if looks_like_document_metadata(topic.title):
        raise JobFailure(
            code="lesson_quality_failed",
            detail="topic.title looks like document/header metadata, not curriculum",
            retryable=False,
        )

    snapshot = (
        payload.get("source_snapshot") if isinstance(payload.get("source_snapshot"), dict) else {}
    )
    warnings: list[str] = []
    if isinstance(snapshot.get("warnings"), list):
        warnings.extend(str(w) for w in snapshot["warnings"] if w)

    rows = _chunk_rows(snapshot)
    evidence = rank_lesson_chunks(rows, topic)
    if rows and not evidence:
        warnings.append("all_snapshot_chunks_filtered_as_low_information")
    if not rows:
        warnings.append("No course material chunks; blocks may be supplementary.")

    active = provider or get_generation_provider()
    generated = _generate_with_provider(topic, evidence, active)
    if generated is None:
        logger.info(
            "lesson_content.using_evidence_composition",
            topic=topic.title,
            evidence=len(evidence),
            provider_configured=active.is_configured,
        )
        composed = _compose_from_evidence(topic, evidence, warnings)
    else:
        composed = _normalize_result(generated, topic, warnings)

    failures = validate_lesson_content(composed, topic, evidence)
    if failures:
        # One repair pass via evidence composition if the model path failed gates.
        if generated is not None:
            logger.warning(
                "lesson_content.llm_failed_validation",
                failures=failures[:12],
                topic=topic.title,
            )
            composed = _compose_from_evidence(topic, evidence, warnings)
            failures = validate_lesson_content(composed, topic, evidence)
        if failures:
            raise JobFailure(
                code="lesson_quality_failed",
                detail="; ".join(failures[:12]),
                retryable=False,
            )

    return composed
