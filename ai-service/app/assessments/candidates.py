"""Building question candidates."""

from __future__ import annotations

import hashlib
import re
from uuid import UUID

import structlog

from app.assessments.policy import AssessmentPolicy, get_policy
from app.assessments.schemas import (
    Difficulty,
    QuestionCandidate,
    QuestionOption,
    QuestionType,
    RubricCriterion,
    ScoringRubric,
    SkillType,
    SourceCitation,
    TopicRef,
)
from app.retrieval.search import SearchResult
from app.tutor.concepts import (
    concept_parts,
    defining_sentence,
    sentences,
    similarity,
    slug,
    split_predicate,
    stems,
)
from app.tutor.evidence import TopicEvidence

logger = structlog.get_logger(__name__)


# Anchored: mid-sentence matching strips "second" out of "second normal form".
_ORDINAL = re.compile(
    r"^\s*(first|second|secondly|third|thirdly|next|then|finally|"
    r"step\s+\d+|\d+[.)])\b[,:]?\s*",
    re.IGNORECASE,
)

# The one case a numeric question can be keyed without a model near it.
_EQUALITY = re.compile(r"(\d+\s*[+\-*/x×]\s*\d+)\s*=\s*(-?\d+(?:\.\d+)?)")

# Slide furniture. A heading is not a claim.
_FURNITURE = re.compile(
    r"^\s*(week\s+\d+|lecture\s+\d+|slide\s+\d+|chapter\s+\d+|outline|agenda|"
    r"contents|summary|introduction|overview|references)\b",
    re.IGNORECASE,
)

# The student can see the case the rule is applied to.
_EXAMPLE_MARKER = re.compile(
    r"\b(for example|for instance|e\.?g\.?|consider|suppose)\b", re.IGNORECASE
)

# A purpose clause: why something is done rather than what it is.
_PURPOSE = re.compile(
    r"\b(?:so\s+that|in\s+order\s+to|to\s+ensure|to\s+reduce|to\s+avoid|"
    r"because|which\s+allows|allowing)\b",
    re.IGNORECASE,
)


def _clean(text: str) -> str:
    return " ".join(text.split()).strip(" .;:,")


def _is_furniture(sentence: str) -> bool:
    if _FURNITURE.match(sentence.strip()):
        return True
    words = sentence.split()
    return len(words) <= 3 and not sentence.rstrip().endswith((".", "?", "!"))


def _head_noun(text: str) -> str:
    for token in re.findall(r"[A-Za-z][A-Za-z0-9_-]*", text):
        lowered = token.lower()
        if lowered in {"a", "an", "the", "only", "all", "any", "every", "no"}:
            continue
        return lowered
    return ""


def fingerprint(prompt: str, answer: str) -> str:
    """A stable identity for a question, independent of its wording."""
    key = "|".join(sorted(stems(prompt))) + "||" + "|".join(sorted(stems(answer)))
    return hashlib.sha256(key.encode()).hexdigest()[:32]


def _citation(result: SearchResult) -> SourceCitation:
    return SourceCitation.from_search_result(result)


def _rubric_from_parts(sentence: str, subject: str) -> ScoringRubric:
    """A marking rubric read out of the lecturer's own sentence."""
    parts = concept_parts(sentence, exclude=subject)
    criteria = [
        RubricCriterion(
            label=part.label,
            accepted_terms=sorted(part.keys),
            required_terms=sorted(part.required),
            # Worth crediting when present, too thin to withhold credit over.
            is_required=part.is_essential,
            weight=1.0 if part.is_essential else 0.5,
        )
        for part in parts
    ]
    return ScoringRubric(criteria=criteria, max_score=1.0)


def _add_contradiction_criteria(
    rubric: ScoringRubric, siblings: list[tuple[str, str]], subject: str
) -> ScoringRubric:
    """Mark the neighbouring concept's distinctive claim as a critical error."""
    own_terms: set[str] = set()
    for criterion in rubric.criteria:
        own_terms |= set(criterion.accepted_terms)

    errors: list[RubricCriterion] = []
    for name, sentence in siblings[:2]:
        parts = concept_parts(sentence, exclude=name)
        distinctive = set()
        for part in parts:
            distinctive |= set(part.keys)
        distinctive -= own_terms
        distinctive -= stems(subject)
        if len(distinctive) < 2:
            continue
        errors.append(
            RubricCriterion(
                label=f"describes {name} instead",
                accepted_terms=sorted(distinctive),
                is_required=False,
                is_critical_error=True,
                weight=1.0,
            )
        )

    if not errors:
        return rubric
    return rubric.model_copy(
        update={"criteria": [*rubric.criteria, *errors]}
    )


def _siblings(
    evidence: TopicEvidence, names: list[str], subject: str
) -> list[tuple[str, str, SearchResult]]:
    """Neighbouring concepts the same material defines."""
    found: list[tuple[str, str, SearchResult]] = []
    subject_keys = stems(subject)
    for name in names:
        cleaned = name.strip()
        if not cleaned or stems(cleaned) == subject_keys:
            continue
        for result in evidence.supporting:
            sentence = defining_sentence(result.text, cleaned, strict=True)
            if sentence and len(sentence.split()) >= 6:
                found.append((cleaned, sentence, result))
                break
    return found


# --- per-format builders ----------------------------------------------------------


def _short_answer(
    sentence: str,
    topic: TopicRef,
    result: SearchResult,
    siblings: list[tuple[str, str, SearchResult]],
    policy: AssessmentPolicy,
) -> QuestionCandidate | None:
    """The core question: what does the source say this does?"""
    parts = split_predicate(sentence, topic.title)
    if parts is None:
        return None
    _, template, answer = parts

    head = _head_noun(answer)
    head_prefix = f"{head} " if "{head}" in template and head else ""
    prompt = template.format(subject=topic.title, head=head_prefix)

    rubric = _rubric_from_parts(sentence, topic.title)
    if not rubric.criteria:
        return None
    rubric = _add_contradiction_criteria(
        rubric, [(n, s) for n, s, _ in siblings], topic.title
    )

    skill = (
        SkillType.UNDERSTANDING if _PURPOSE.search(answer) else SkillType.RECALL
    )
    return QuestionCandidate(
        prompt=prompt,
        question_type=QuestionType.SHORT_ANSWER,
        expected_answer=_clean(answer).rstrip(".") + ".",
        rubric=rubric,
        explanation=sentence,
        difficulty=Difficulty.EASY if skill is SkillType.RECALL else Difficulty.MEDIUM,
        skill_type=skill,
        source_refs=[_citation(result)],
        source_sentence=sentence,
        source_chunk_uuid=result.chunk_uuid,
        topic_uuid=topic.topic_uuid,
        topic_title=topic.title,
        fingerprint=fingerprint(prompt, answer),
    )


# Swapping one for another the source uses gives a plausible, explainable wrong.
_QUANTIFIERS = (
    ("both", ("either", "one", "the left", "the right")),
    ("either", ("both",)),
    ("all", ("only", "some")),
    ("every", ("only", "some")),
    ("only", ("all", "every")),
    ("matching", ("unmatched", "every")),
    ("excluded", ("included",)),
    ("included", ("excluded",)),
)


def _altered_key(key_text: str, corpus: str) -> tuple[str, str] | None:
    """The key with one quantifier swapped for another the source uses."""
    lowered = key_text.lower()
    corpus_lower = " ".join(corpus.lower().split())
    for original, replacements in _QUANTIFIERS:
        if not re.search(rf"\b{original}\b", lowered):
            continue
        for replacement in replacements:
            if replacement not in corpus_lower:
                continue
            altered = re.sub(
                rf"\b{original}\b", replacement, key_text, count=1, flags=re.IGNORECASE
            )
            if altered.lower() == lowered:
                continue
            # A grammatically odd option is a giveaway.
            if replacement in {"either", "one"}:
                altered = re.sub(
                    rf"\b{replacement}\s+(\w+?)s\b",
                    rf"{replacement} \1",
                    altered,
                    count=1,
                )
            return (
                _clean(altered),
                f'Your materials say "{original}" here, not "{replacement}".',
            )
    return None


def _distractor_pool(
    evidence: TopicEvidence,
    subject: str,
    key_text: str,
    siblings: list[tuple[str, str, SearchResult]],
) -> list[tuple[str, str]]:
    """Wrong-but-plausible options, and why each is wrong."""
    pool: list[tuple[str, str]] = []
    key_keys = stems(key_text)

    for name, sentence, _ in siblings:
        parts = split_predicate(sentence, name)
        if parts is None:
            continue
        _, _, claim = parts
        claim = _clean(claim)
        if not claim or len(claim.split()) < 3:
            continue
        # Too close to the key is a second correct answer, not a distractor.
        if similarity(stems(claim), key_keys) > 0.75:
            continue
        pool.append((claim, f"That describes {name}, not {subject}."))

    # Wrong for this question, and recognisably about the right subject.
    for result in evidence.supporting:
        for sentence in sentences(result.text):
            if _is_furniture(sentence) or sentence == key_text:
                continue
            parts = split_predicate(sentence, subject)
            if parts is None:
                continue
            _, _, claim = parts
            claim = _clean(claim)
            overlap = similarity(stems(claim), key_keys)
            if not claim or len(claim.split()) < 3 or overlap > 0.75 or overlap < 0.05:
                continue
            pool.append(
                (claim, f"Your materials say this about {subject}, but it is "
                        f"not the answer to this question.")
            )
            break

    return pool


def _multiple_choice(
    short_answer: QuestionCandidate,
    evidence: TopicEvidence,
    topic: TopicRef,
    siblings: list[tuple[str, str, SearchResult]],
    policy: AssessmentPolicy,
) -> QuestionCandidate | None:
    """The same question with options, when the material supports distractors."""
    quality = policy.quality
    key = _clean(short_answer.expected_answer)
    corpus = " ".join(result.text for result in evidence.supporting)

    pool = _distractor_pool(
        evidence, topic.title, short_answer.source_sentence, siblings
    )
    altered = _altered_key(key, corpus)
    if altered is not None:
        pool.append(altered)

    chosen: list[tuple[str, str]] = []
    for claim, rationale in pool:
        if any(similarity(stems(claim), stems(c)) > 0.7 for c, _ in chosen):
            continue
        chosen.append((claim, rationale))
        if len(chosen) >= quality.maximum_options - 1:
            break

    if len(chosen) < quality.minimum_options - 1:
        return None

    options = [
        QuestionOption(
            text=key,
            is_correct=True,
            rationale=short_answer.source_sentence,
            source_refs=list(short_answer.source_refs),
        )
    ]
    options += [
        QuestionOption(text=claim, is_correct=False, rationale=rationale)
        for claim, rationale in chosen
    ]

    # Built from the template, not by editing the prompt, which mangles the wording.
    parts = split_predicate(short_answer.source_sentence, topic.title)
    template = parts[1] if parts else "What is {subject}?"
    if template == "What is {subject}?":
        mcq_prompt = f"Which of these describes {topic.title}?"
    else:
        mcq_prompt = template.replace("What {head}does", "Which of these does")
        mcq_prompt = mcq_prompt.replace("What does", "Which of these does")
        mcq_prompt = mcq_prompt.format(subject=topic.title, head="")

    return QuestionCandidate(
        prompt=mcq_prompt,
        question_type=QuestionType.MULTIPLE_CHOICE,
        options=options,
        expected_answer=key,
        explanation=short_answer.explanation,
        difficulty=short_answer.difficulty,
        skill_type=short_answer.skill_type,
        source_refs=list(short_answer.source_refs),
        source_sentence=short_answer.source_sentence,
        source_chunk_uuid=short_answer.source_chunk_uuid,
        topic_uuid=topic.topic_uuid,
        topic_title=topic.title,
        fingerprint=fingerprint(mcq_prompt, key),
    )


def _true_false(
    topic: TopicRef,
    own_sentence: str,
    own_result: SearchResult,
    siblings: list[tuple[str, str, SearchResult]],
) -> list[QuestionCandidate]:
    """Binary statements whose truth the source settles."""
    candidates: list[QuestionCandidate] = []
    own = split_predicate(own_sentence, topic.title)
    if own is None:
        return candidates
    _, _, own_claim = own
    own_claim = _clean(own_claim)

    if len(own_claim.split()) >= 3:
        prompt = f"True or false: {topic.title} gives {own_claim}."
        candidates.append(
            QuestionCandidate(
                prompt=prompt,
                question_type=QuestionType.TRUE_FALSE,
                options=[
                    QuestionOption(text="True", is_correct=True),
                    QuestionOption(text="False", is_correct=False),
                ],
                expected_answer="True",
                explanation=own_sentence,
                difficulty=Difficulty.EASY,
                skill_type=SkillType.UNDERSTANDING,
                source_refs=[_citation(own_result)],
                source_sentence=own_sentence,
                source_chunk_uuid=own_result.chunk_uuid,
                topic_uuid=topic.topic_uuid,
                topic_title=topic.title,
                fingerprint=fingerprint(prompt, "true"),
            )
        )

    for name, sentence, result in siblings[:1]:
        sibling = split_predicate(sentence, name)
        if sibling is None:
            continue
        _, _, claim = sibling
        claim = _clean(claim)
        if len(claim.split()) < 3 or len(claim.split()) > 18:
            continue
        if similarity(stems(claim), stems(own_claim)) > 0.7:
            continue
        prompt = f"True or false: {topic.title} gives {claim}."
        candidates.append(
            QuestionCandidate(
                prompt=prompt,
                question_type=QuestionType.TRUE_FALSE,
                options=[
                    QuestionOption(text="True", is_correct=False),
                    QuestionOption(text="False", is_correct=True),
                ],
                expected_answer="False",
                explanation=f"That describes {name}. {own_sentence}",
                difficulty=Difficulty.MEDIUM,
                skill_type=SkillType.ANALYSIS,
                source_refs=[_citation(own_result), _citation(result)],
                source_sentence=sentence,
                source_chunk_uuid=own_result.chunk_uuid,
                topic_uuid=topic.topic_uuid,
                topic_title=topic.title,
                fingerprint=fingerprint(prompt, "false"),
            )
        )
    return candidates


def _ordering(
    topic: TopicRef, result: SearchResult
) -> QuestionCandidate | None:
    """An ordered procedure the source lays out."""
    steps = [s for s in sentences(result.text) if _ORDINAL.match(s)]
    if len(steps) < 3:
        return None

    options = [
        QuestionOption(text=_clean(_ORDINAL.sub("", step, count=1)), is_correct=True)
        for step in steps[:5]
    ]
    if any(len(option.text.split()) < 2 for option in options):
        return None

    prompt = f"Put the steps of {topic.title} in the order your materials give."
    return QuestionCandidate(
        prompt=prompt,
        question_type=QuestionType.ORDERING,
        options=options,
        expected_answer=" -> ".join(option.text for option in options),
        explanation=" ".join(steps[:5]),
        difficulty=Difficulty.MEDIUM,
        skill_type=SkillType.PROCEDURAL,
        max_score=float(len(options)),
        source_refs=[_citation(result)],
        source_sentence=steps[0],
        source_chunk_uuid=result.chunk_uuid,
        topic_uuid=topic.topic_uuid,
        topic_title=topic.title,
        fingerprint=fingerprint(prompt, options[0].text),
    )


def _matching(
    topic: TopicRef,
    own_sentence: str,
    own_result: SearchResult,
    siblings: list[tuple[str, str, SearchResult]],
) -> QuestionCandidate | None:
    """Concepts paired with what the material says each does."""
    pairs: list[tuple[str, str]] = []
    # Citing only the topic's page would leave most of the key unsourced.
    refs = [_citation(own_result)]
    own = split_predicate(own_sentence, topic.title)
    if own is None:
        return None
    _, _, own_claim = own
    pairs.append((topic.title, _clean(own_claim)))

    for name, sentence, sibling_result in siblings:
        parts = split_predicate(sentence, name)
        if parts is None:
            continue
        _, _, claim = parts
        claim = _clean(claim)
        if similarity(stems(claim), stems(own_claim)) > 0.7:
            # Two descriptions this alike cannot be matched unambiguously.
            continue
        pairs.append((name, claim))
        refs.append(_citation(sibling_result))
        if len(pairs) >= 4:
            break

    if len(pairs) < 2:
        return None

    prompt = (
        "Match each term to what your materials say it does: "
        + ", ".join(name for name, _ in pairs)
        + "."
    )
    options = [
        QuestionOption(text=f"{name} -> {claim}", is_correct=True)
        for name, claim in pairs
    ]
    return QuestionCandidate(
        prompt=prompt,
        question_type=QuestionType.MATCHING,
        options=options,
        expected_answer="; ".join(f"{name} = {claim}" for name, claim in pairs),
        explanation=own_sentence,
        difficulty=Difficulty.MEDIUM,
        skill_type=SkillType.ANALYSIS,
        max_score=float(len(pairs)),
        source_refs=refs,
        source_sentence=own_sentence,
        source_chunk_uuid=own_result.chunk_uuid,
        topic_uuid=topic.topic_uuid,
        topic_title=topic.title,
        fingerprint=fingerprint(prompt, options[0].text),
    )


def _numeric(
    topic: TopicRef, sentence: str, result: SearchResult
) -> list[QuestionCandidate]:
    """Stated arithmetic, keyed and marked without a model anywhere near it."""
    found: list[QuestionCandidate] = []
    for expression, value in _EQUALITY.findall(sentence):
        expression = _clean(expression)
        prompt = f"What is {expression}?"
        found.append(
            QuestionCandidate(
                prompt=prompt,
                question_type=QuestionType.NUMERIC,
                expected_answer=value,
                explanation=sentence,
                difficulty=Difficulty.EASY,
                skill_type=SkillType.RECALL,
                source_refs=[_citation(result)],
                source_sentence=sentence,
                source_chunk_uuid=result.chunk_uuid,
                topic_uuid=topic.topic_uuid,
                topic_title=topic.title,
                fingerprint=fingerprint(prompt, value),
            )
        )
    return found


# --- the entry point --------------------------------------------------------------


def build_candidates(
    evidence: TopicEvidence,
    topic: TopicRef,
    policy: AssessmentPolicy | None = None,
) -> list[QuestionCandidate]:
    """Every question this material could honestly be asked."""
    active = policy or get_policy()
    limits = active.generation

    names = [*topic.important_concepts, *topic.sibling_topic_titles]
    siblings = _siblings(evidence, names, topic.title)

    own_sentence, own_result = "", None
    for result in evidence.supporting:
        sentence = defining_sentence(result.text, topic.title)
        if sentence and not _is_furniture(sentence):
            own_sentence, own_result = sentence, result
            break

    candidates: list[QuestionCandidate] = []
    per_chunk: dict[UUID | None, int] = {}
    per_sentence: dict[str, int] = {}

    def accept(candidate: QuestionCandidate | None) -> None:
        if candidate is None:
            return
        chunk = candidate.source_chunk_uuid
        key = _clean(candidate.source_sentence).lower()
        if per_chunk.get(chunk, 0) >= limits.maximum_questions_per_chunk:
            return
        if per_sentence.get(key, 0) >= limits.maximum_questions_per_sentence:
            return
        per_chunk[chunk] = per_chunk.get(chunk, 0) + 1
        per_sentence[key] = per_sentence.get(key, 0) + 1
        candidates.append(candidate)

    if own_sentence and own_result is not None:
        short = _short_answer(own_sentence, topic, own_result, siblings, active)
        if short is not None:
            # One form per claim. Multiple choice wins: marked by comparison.
            mcq = _multiple_choice(short, evidence, topic, siblings, active)
            accept(mcq if mcq is not None else short)

        for candidate in _true_false(topic, own_sentence, own_result, siblings):
            candidates.append(candidate)

        matching = _matching(topic, own_sentence, own_result, siblings)
        if matching is not None:
            candidates.append(matching)

    for result in evidence.supporting:
        ordering = _ordering(topic, result)
        if ordering is not None:
            candidates.append(ordering)
        for sentence in sentences(result.text):
            if _is_furniture(sentence):
                continue
            for numeric in _numeric(topic, sentence, result):
                accept(numeric)
            if sentence != own_sentence:
                other = _short_answer(sentence, topic, result, siblings, active)
                accept(other)

    capped = candidates[: limits.maximum_candidates]
    logger.info(
        "assessments.candidates_built",
        topic=topic.title,
        supporting_chunks=len(evidence.supporting),
        candidates=len(capped),
        types=sorted({c.question_type.value for c in capped}),
    )
    return capped


def explanatory_words(evidence: TopicEvidence) -> int:
    """How much the supporting material actually says."""
    return sum(
        result.word_count or len(result.text.split())
        for result in evidence.supporting
    )


def supportable_skills(
    evidence: TopicEvidence,
    topic: TopicRef | None = None,
    policy: AssessmentPolicy | None = None,
) -> set[SkillType]:
    """Which kinds of thinking this material can honestly be asked about."""
    active = policy or get_policy()
    limits = active.generation
    words = explanatory_words(evidence)
    corpus = " ".join(result.text for result in evidence.supporting)

    skills = {SkillType.RECALL}

    # A stated reason, not a mere statement, can be asked about as understanding.
    if words >= limits.sparse_word_threshold or _PURPOSE.search(corpus):
        skills.add(SkillType.UNDERSTANDING)

    # Telling two things apart needs two things the material defines.
    named = list(topic.important_concepts) + list(topic.sibling_topic_titles) if (
        topic is not None
    ) else []
    if _siblings(evidence, named, topic.title if topic else ""):
        skills.add(SkillType.ANALYSIS)

    # Its presence settles the matter; its length does not.
    if any(
        sum(1 for s in sentences(result.text) if _ORDINAL.match(s)) >= 3
        for result in evidence.supporting
    ):
        skills.add(SkillType.PROCEDURAL)

    # A worked example is what makes an application question answerable.
    if _EXAMPLE_MARKER.search(corpus) or words >= limits.application_word_threshold:
        skills.add(SkillType.APPLICATION)

    # Needs a stated rule plus context, so it is the one skill gated on volume.
    if words >= limits.application_word_threshold and SkillType.ANALYSIS in skills:
        skills.add(SkillType.TRANSFER)

    return skills


def concept_slug(topic: TopicRef) -> str:
    return slug(topic.title)
