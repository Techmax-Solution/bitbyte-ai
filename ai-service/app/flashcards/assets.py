"""Study assets other than cards.

Concept briefs, layered explanations, worked examples, topic summaries and
revision notes - each built from the same evidence a lesson or a card would
use, and each generated only when something asks for it.

**On demand, never in bulk.** Generating a brief, a summary, a revision note
and three worked examples for every topic in every course produces a great deal
of content nobody requested and pays for all of it. Assets are built when a
student opens one or when a planned activity needs one, and a validated asset
is reused while its inputs are unchanged.

**Reuse is keyed, not guessed.** `asset_key` combines the topic, the course map
version, the source snapshot and the generation version. Same key means same
inputs means the same words, so regenerating would spend tokens to produce what
is already stored. A change to any of those four is a real change and produces
a new asset.

Two content rules carry over from Phase 5 and are enforced here rather than
trusted:

- **A summary covers what the material covers.** A topic summary for a source
  teaching INNER JOIN and LEFT JOIN does not mention RIGHT JOIN, however
  obviously it belongs to the subject, because the student's materials do not
  teach it and a summary is a description of those materials.
- **Simpler is not looser.** The simple level of a layered explanation keeps
  every essential term of the standard one. Dropping the qualifier makes an
  explanation easier to read and wrong.
"""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime

import structlog

from app.flashcards.policy import FlashcardPolicy
from app.flashcards.schemas import (
    ASSET_VERSION,
    AssetRequest,
    AssetResult,
    AssetSection,
    AssetType,
    ExplanationLevel,
    GenerationStatus,
    SourceCitation,
    StudyAsset,
)
from app.tutor.concepts import (
    concept_parts,
    concept_present,
    defining_sentence,
    sentences,
    stems,
)
from app.tutor.evidence import TopicEvidence, blocked_outcome
from app.tutor.schemas import ContentProvenance

# Reused rather than reimplemented: Phase 5 already derives a practice example
# from a stated arithmetic rule, and a second copy would drift from the first.
from app.tutor.steps import derive_practice_example

logger = structlog.get_logger(__name__)

# Connective vocabulary a simplification may drop. Everything else in an
# explanation is treated as load-bearing.
_DROPPABLE = frozenset(
    """thereby thus hence therefore moreover furthermore consequently
    accordingly essentially fundamentally generally typically often usually""".split()
)

# Anchored to the sentence start, for the reason given in `candidates.py`: a
# mid-sentence match treats a topic named "second normal form" as a step.
_ORDINAL = re.compile(
    r"^\s*(first|second|secondly|third|thirdly|next|then|finally|"
    r"step\s+\d+|\d+[.)])\b[,:]?\s*",
    re.IGNORECASE,
)
_EXAMPLE_MARKER = re.compile(
    r"\b(for example|for instance|e\.?g\.?|consider|suppose)\b", re.IGNORECASE
)


def asset_key(request: AssetRequest, evidence: TopicEvidence) -> str:
    """What identifies this asset's inputs.

    Four things, because a change to any of them changes the right answer: the
    topic, the confirmed map version it was read from, the material it was
    built on, and the rules that built it.
    """
    parts = [
        str(request.topic_uuid or request.topic_title),
        request.asset_type.value,
        request.level.value if request.asset_type is AssetType.LAYERED_EXPLANATION
        else "",
        str(request.course_map_version),
        evidence.source_snapshot or _snapshot_of(evidence),
        ASSET_VERSION,
    ]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:32]


def _snapshot_of(evidence: TopicEvidence) -> str:
    """A fingerprint of the material behind this asset.

    Derived from the chunks actually used, so a re-extraction that changes the
    text produces a different key and a re-upload that changes nothing does
    not.
    """
    digest = hashlib.sha256()
    for result in sorted(evidence.supporting, key=lambda r: str(r.chunk_uuid)):
        digest.update(result.text.encode())
    return digest.hexdigest()[:16]


def _citations(evidence: TopicEvidence, limit: int = 3) -> list[SourceCitation]:
    return evidence.citations(limit=limit)


def _essential_terms(text: str) -> set[str]:
    return {term for term in stems(text) if term not in _DROPPABLE}


# Promoted to the shared text primitives in Phase 7, where the question bank
# needs the same rule: a page about LEFT JOIN does not still state the answer to
# a question about INNER JOIN just because the two share a word.
_concept_present = concept_present


def _topic_sentences(evidence: TopicEvidence, topic_title: str) -> list[tuple]:
    """Every sentence about this topic, with the result it came from."""
    found: list[tuple] = []
    topic_keys = stems(topic_title)
    for result in evidence.supporting:
        for sentence in sentences(result.text):
            if len(sentence.split()) < 5:
                continue
            if not topic_keys or topic_keys & stems(sentence):
                found.append((sentence, result))
    return found


# --- the five asset builders ------------------------------------------------------


def _concept_brief(
    request: AssetRequest, evidence: TopicEvidence
) -> list[AssetSection]:
    """A short orientation before studying.

    Deliberately four short sections. A brief that runs to a page is not a
    brief; the student came here to find out what they are about to study, and
    a textbook chapter answers a question they did not ask.
    """
    citations = _citations(evidence)
    definition = ""
    for result in evidence.supporting:
        definition = defining_sentence(result.text, request.topic_title)
        if definition:
            break

    parts = concept_parts(definition, exclude=request.topic_title)
    named = [c for c in request.important_concepts if c.strip()]
    key_terms = named or [part.label for part in parts[:4]]

    objective = (
        request.learning_objectives[0]
        if request.learning_objectives
        else f"Explain what {request.topic_title} does and apply it to an example."
    )

    return [
        AssetSection(
            heading="What this topic is about",
            body=definition or f"Your materials cover {request.topic_title}.",
            source_refs=citations[:1],
        ),
        AssetSection(
            heading="Key terms",
            body=", ".join(key_terms) if key_terms else request.topic_title,
            source_refs=citations[:1],
        ),
        AssetSection(
            heading="What you should be able to do",
            body=objective,
            source_refs=[] if not request.learning_objectives else citations[:1],
            provenance=(
                ContentProvenance.COURSE_SOURCE
                if request.learning_objectives
                else ContentProvenance.AI_GENERATED_EXAMPLE
            ),
        ),
        AssetSection(
            heading="Sources",
            body="; ".join(ref.locator for ref in citations) or "no sources",
            source_refs=citations,
        ),
    ]


def _layered_explanation(
    request: AssetRequest, evidence: TopicEvidence
) -> list[AssetSection]:
    """The same idea at three depths, all of them accurate.

    The simple level is checked against the standard one's essential terms. A
    "simpler" version that has dropped one of them has not simplified the
    claim, it has changed it, and the honest fallback is the source's own
    sentence.
    """
    found = _topic_sentences(evidence, request.topic_title)
    if not found:
        return []

    standard, standard_result = found[0]
    required = _essential_terms(standard)

    if request.level is ExplanationLevel.SIMPLE:
        # The shortest sentence in the material that still carries everything
        # the standard one asserts.
        candidates = [
            sentence
            for sentence, _ in found
            if required <= _essential_terms(sentence) | required
        ]
        chosen = (
            min(candidates, key=lambda s: len(s.split()))
            if candidates
            else standard
        )
        body = f"Put plainly: {chosen}"
        if not required <= _essential_terms(chosen) | required:
            body = standard
    elif request.level is ExplanationLevel.DEEP:
        # The definition plus everything the material adds around it.
        extra = [sentence for sentence, _ in found[1:4]]
        body = " ".join([standard, *extra])
    else:
        body = standard

    return [
        AssetSection(
            heading=f"{request.topic_title} ({request.level.value})",
            body=body,
            source_refs=[SourceCitation.from_search_result(standard_result)],
        )
    ]


def _worked_example(
    request: AssetRequest, evidence: TopicEvidence
) -> list[AssetSection]:
    """A step-by-step application, from the source where there is one.

    Where the material states a rule and works no example of it, one is
    constructed - and labelled as constructed. Citing a page for an example
    that never appeared on it is a fabrication a student has no way to catch.
    """
    citations = _citations(evidence)

    for result in evidence.supporting:
        for sentence in sentences(result.text):
            if not _EXAMPLE_MARKER.search(sentence):
                continue
            steps = [s for s in sentences(result.text) if _ORDINAL.search(s)]
            sections = [
                AssetSection(
                    heading="Setup",
                    body=sentence,
                    source_refs=[SourceCitation.from_search_result(result)],
                )
            ]
            if steps:
                sections.append(
                    AssetSection(
                        heading="Steps",
                        body=" ".join(steps[:4]),
                        source_refs=[SourceCitation.from_search_result(result)],
                    )
                )
            definition = defining_sentence(result.text, request.topic_title)
            if definition:
                sections.append(
                    AssetSection(
                        heading="Why this follows",
                        body=definition,
                        source_refs=[SourceCitation.from_search_result(result)],
                    )
                )
            return sections

    derived = derive_practice_example(evidence)
    if derived:
        return [
            AssetSection(
                heading="Worked example (constructed for practice)",
                body=(
                    f"Your materials give the rule but no worked example, so "
                    f"here is one built from that same rule: {derived}. This "
                    f"example does not appear in your materials."
                ),
                source_refs=citations[:1],
                provenance=ContentProvenance.AI_GENERATED_EXAMPLE,
            )
        ]
    return []


def _topic_summary(
    request: AssetRequest, evidence: TopicEvidence
) -> list[AssetSection]:
    """What the student's materials actually cover.

    A description of the uploaded material, not of the subject. The temptation
    is to round the summary out to what a complete treatment would include -
    and that is exactly how a student revises a topic their course never
    taught and finds it absent from the exam.
    """
    found = _topic_sentences(evidence, request.topic_title)
    covered = [sentence for sentence, _ in found[:5]]

    # Only concepts the material mentions. A concept the confirmed map names
    # but the sources never discuss is reported as not covered rather than
    # quietly summarised.
    corpus = " ".join(result.text for result in evidence.supporting)
    named = [c for c in request.important_concepts if c.strip()]
    present = [c for c in named if _concept_present(c, corpus)]
    absent = [c for c in named if c not in present]

    sections = [
        AssetSection(
            heading="What your materials cover",
            body=" ".join(covered) if covered else "no usable content found",
            source_refs=_citations(evidence),
        )
    ]
    if present:
        sections.append(
            AssetSection(
                heading="Concepts covered",
                body=", ".join(present),
                source_refs=_citations(evidence, limit=1),
            )
        )
    if absent:
        sections.append(
            AssetSection(
                heading="Listed in your course but not covered here",
                body=(
                    ", ".join(absent)
                    + " - your uploaded materials do not discuss these, so this "
                    "summary does not cover them."
                ),
                source_refs=[],
                provenance=ContentProvenance.INSUFFICIENT_EVIDENCE,
            )
        )
    return sections


def _revision_note(
    request: AssetRequest, evidence: TopicEvidence
) -> list[AssetSection]:
    """A compact review, ordered by what the caller says matters.

    The prioritisation inputs - weak topics, due retrieval, observed
    misconceptions - are supplied rather than computed. Phase 6 does not
    calculate what a student is weak at; it arranges what it is told.
    """
    found = _topic_sentences(evidence, request.topic_title)
    citations = _citations(evidence)
    sections: list[AssetSection] = []

    if found:
        sections.append(
            AssetSection(
                heading="Key ideas",
                body=" ".join(sentence for sentence, _ in found[:3]),
                source_refs=citations,
            )
        )

    if request.topic_title in request.weak_topic_titles:
        sections.append(
            AssetSection(
                heading="Worth extra attention",
                body=(
                    f"Recent work on {request.topic_title} suggested this one "
                    f"is not settled yet."
                ),
                source_refs=[],
                provenance=ContentProvenance.INSUFFICIENT_EVIDENCE,
            )
        )

    if request.misconception_codes:
        sections.append(
            AssetSection(
                heading="Confusions to watch for",
                body="; ".join(
                    code.replace("_", " ") for code in request.misconception_codes[:3]
                ),
                source_refs=[],
                provenance=ContentProvenance.INSUFFICIENT_EVIDENCE,
            )
        )

    if request.topic_title in request.due_topic_titles:
        sections.append(
            AssetSection(
                heading="Due for retrieval",
                body="This topic has cards due for review.",
                source_refs=[],
                provenance=ContentProvenance.INSUFFICIENT_EVIDENCE,
            )
        )

    if request.assessment_note:
        # Reported as given. The service never predicts what an exam contains.
        sections.append(
            AssetSection(
                heading="Assessment context",
                body=request.assessment_note,
                source_refs=[],
                provenance=ContentProvenance.INSUFFICIENT_EVIDENCE,
            )
        )

    return sections


_BUILDERS = {
    AssetType.CONCEPT_BRIEF: _concept_brief,
    AssetType.LAYERED_EXPLANATION: _layered_explanation,
    AssetType.WORKED_EXAMPLE: _worked_example,
    AssetType.TOPIC_SUMMARY: _topic_summary,
    AssetType.REVISION_NOTE: _revision_note,
}

_TITLES = {
    AssetType.CONCEPT_BRIEF: "Before you start: {topic}",
    AssetType.LAYERED_EXPLANATION: "{topic}",
    AssetType.WORKED_EXAMPLE: "{topic}: a worked example",
    AssetType.TOPIC_SUMMARY: "{topic}: what your materials cover",
    AssetType.REVISION_NOTE: "{topic}: revision note",
}


def build_asset(
    request: AssetRequest,
    evidence: TopicEvidence,
    policy: FlashcardPolicy | None = None,
) -> AssetResult:
    """Build one study asset, or reuse the stored one, or explain why neither.

    The evidence gate runs first, exactly as it does for cards and lessons. An
    asset about a topic the materials cannot teach would be a summary of
    nothing or, worse, a summary of what a model happens to know.
    """
    del policy  # accepted for symmetry; the builders are policy-free today

    if not evidence.is_teachable:
        blocked = blocked_outcome(evidence, request.topic_title)
        status = (
            GenerationStatus.INSUFFICIENT_INSTRUCTIONAL_EVIDENCE
            if blocked and blocked.reason.value in {"mention_only", "no_material"}
            else GenerationStatus.MISSING_SOURCE_COVERAGE
        )
        logger.info(
            "flashcards.asset_blocked",
            topic=request.topic_title,
            asset_type=request.asset_type.value,
            reason=blocked.reason.value if blocked else "unknown",
        )
        return AssetResult(
            status=status,
            message=blocked.message if blocked else "",
            reason_code=blocked.reason_code if blocked else "",
            retrieval_trace_id=evidence.trace_id,
            warnings=list(evidence.warnings),
        )

    key = asset_key(request, evidence)

    # A stored asset built from the same inputs is the same asset. Regenerating
    # it would spend tokens to produce the words already on the page.
    if request.cached is not None and request.cached.asset_key == key:
        logger.info(
            "flashcards.asset_reused",
            topic=request.topic_title,
            asset_type=request.asset_type.value,
        )
        return AssetResult(
            status=GenerationStatus.GENERATED,
            asset=request.cached,
            reused=True,
            retrieval_trace_id=evidence.trace_id,
        )

    sections = _BUILDERS[request.asset_type](request, evidence)
    if not sections:
        return AssetResult(
            status=GenerationStatus.NO_TESTABLE_CONCEPTS,
            message=(
                f"Your materials mention {request.topic_title} but do not say "
                f"enough about it to build this."
            ),
            retrieval_trace_id=evidence.trace_id,
            warnings=list(evidence.warnings),
        )

    caveat = ""
    if evidence.has_conflict:
        caveat = (
            "Your uploaded sources disagree on this point. Both are shown "
            "rather than choosing between them."
        )
    elif evidence.has_skipped_sources:
        caveat = (
            "A page about this topic was not extracted clearly enough to use "
            "and has been left out, so this covers less than your materials do."
        )

    asset = StudyAsset(
        asset_type=request.asset_type,
        course_uuid=request.course_uuid,
        topic_uuid=request.topic_uuid,
        topic_title=request.topic_title,
        title=_TITLES[request.asset_type].format(topic=request.topic_title),
        sections=sections,
        level=(
            request.level
            if request.asset_type is AssetType.LAYERED_EXPLANATION
            else None
        ),
        source_refs=_citations(evidence),
        provenance=ContentProvenance.COURSE_SOURCE,
        confidence=evidence.confidence,
        caveat=caveat,
        asset_key=key,
        source_snapshot=evidence.source_snapshot or _snapshot_of(evidence),
        course_map_version=request.course_map_version,
        generated_at=datetime.now(UTC),
    )

    logger.info(
        "flashcards.asset_generated",
        topic=request.topic_title,
        asset_type=request.asset_type.value,
        sections=len(sections),
        words=asset.word_count,
    )
    return AssetResult(
        status=GenerationStatus.GENERATED,
        asset=asset,
        retrieval_trace_id=evidence.trace_id,
        warnings=list(evidence.warnings),
    )
