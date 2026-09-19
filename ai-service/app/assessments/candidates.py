"""Building question candidates.

Turning a source passage into things a student can be asked, by reading it
rather than by knowing the subject.

Every candidate here is derived from a sentence the lecturer wrote. That
construction is deliberately mechanical, and it is what makes the central
product rule hold by construction rather than by inspection: a source teaching
only addition cannot produce a multiplication question, because there is no
multiplication sentence to turn into one.

The question-type choice is made by sentence shape rather than by a quota. An
ordered procedure yields an ordering question; two neighbouring concepts the
material defines yield a matching question and a true/false one; an arithmetic
equality yields a numeric question. Asking for "two of each type" would produce
types the material cannot support, which is exactly how question banks fill up
with items whose answers are not in the course.

Distractors are the part that separates an assessment engine from a flashcard
generator, and the part most easily got wrong. A distractor has to be wrong,
plausible, and wrong *for a reason the source can explain*. Three failures to
avoid:

- **A second correct answer.** Two options that both answer the question make
  the item unmarkable however confident the key is.
- **The Banana option.** An implausible distractor tests nothing, because the
  student eliminates it without knowing anything.
- **An unsupported distractor.** An option asserting something the course never
  covers cannot be explained to the student who picked it.

So distractors come from the same material: a neighbouring concept's predicate,
a negated version of the key, or another claim from the same passage - and each
is checked for being neither too close to the key nor too far from the topic.

Nothing here decides what is published. These are candidates; the quality gate
decides, and most of what makes a question bank good is what it throws away.
"""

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


# An ordered procedure, anchored to the sentence start. Mid-sentence matching
# treats "Applying second normal form" as a step and strips the word "second"
# out of the topic's own name.
_ORDINAL = re.compile(
    r"^\s*(first|second|secondly|third|thirdly|next|then|finally|"
    r"step\s+\d+|\d+[.)])\b[,:]?\s*",
    re.IGNORECASE,
)

# A stated equality: the one case where a numeric question can be keyed and
# marked without a model anywhere near it.
_EQUALITY = re.compile(r"(\d+\s*[+\-*/x×]\s*\d+)\s*=\s*(-?\d+(?:\.\d+)?)")

# Slide furniture. A heading is not a claim.
_FURNITURE = re.compile(
    r"^\s*(week\s+\d+|lecture\s+\d+|slide\s+\d+|chapter\s+\d+|outline|agenda|"
    r"contents|summary|introduction|overview|references)\b",
    re.IGNORECASE,
)

# A source's own worked example: what makes an application question
# answerable, because the student can see the case the rule is applied to.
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
    """A stable identity for a question, independent of its wording.

    Built from the comparable forms of the prompt and answer rather than their
    text, so a reworded version of the same question has the same fingerprint.
    That is what the delivery history needs: "has this student been asked this
    recently" is a question about the claim being tested, not the sentence.
    """
    key = "|".join(sorted(stems(prompt))) + "||" + "|".join(sorted(stems(answer)))
    return hashlib.sha256(key.encode()).hexdigest()[:32]


def _citation(result: SearchResult) -> SourceCitation:
    return SourceCitation.from_search_result(result)


def _rubric_from_parts(sentence: str, subject: str) -> ScoringRubric:
    """A marking rubric read out of the lecturer's own sentence.

    The criteria are the clauses of the definition. Marking against them is
    what lets "it returns the rows that line up in both tables" earn full
    credit while "it joins tables" earns partial - neither of which an exact
    string comparison or an embedding similarity gets right.
    """
    parts = concept_parts(sentence, exclude=subject)
    criteria = [
        RubricCriterion(
            label=part.label,
            accepted_terms=sorted(part.keys),
            required_terms=sorted(part.required),
            # A single-word part is an object the clause acts on: worth
            # crediting when present, too thin to withhold credit over.
            is_required=part.is_essential,
            weight=1.0 if part.is_essential else 0.5,
        )
        for part in parts
    ]
    return ScoringRubric(criteria=criteria, max_score=1.0)


def _add_contradiction_criteria(
    rubric: ScoringRubric, siblings: list[tuple[str, str]], subject: str
) -> ScoringRubric:
    """Mark the neighbouring concept's distinctive claim as a critical error.

    This is what catches the contradiction case: a student who says "INNER JOIN
    returns matching rows, and keeps every row from the left table" has stated
    the right thing and then the wrong thing, and should not be paid for the
    first half.
    """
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
    """Neighbouring concepts the same material defines.

    Strict name matching, for the reason Phases 5 and 6 both learned: "INNER
    JOIN" and "LEFT JOIN" share the word "join", and a loose match compares a
    definition with itself.
    """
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
    """The core question: what does the source say this does?

    Marked against a rubric rather than a model answer, so the student may use
    their own words and still be right.
    """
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


# Words that carry the logical force of a claim. Swapping one for another that
# the source also uses produces a distractor that is plausible, wrong, and
# wrong for a reason the material can explain - which is the whole
# specification for a good distractor.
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
    """The key with one quantifier swapped for another the source uses.

    The classic distractor, and the one this material can nearly always
    support: "rows where the condition matches in *both* tables" against "...
    in *either* table". A student who has the idea roughly right and the
    condition wrong picks it, which is exactly what a distractor is for.

    The replacement must itself appear in the source. Inventing a word to make
    a wrong option would put vocabulary in front of the student that their
    course never uses.
    """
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
            # "both tables" becomes "either table", not "either tables". A
            # grammatically odd option is a giveaway: students pick the one
            # that reads wrong without knowing anything about the subject.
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
    """Wrong-but-plausible options, and why each is wrong.

    Drawn from the same material: a neighbouring concept's predicate is the
    best distractor there is, because a student who has confused the two picks
    it and the explanation writes itself.
    """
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

    # Other claims the same passage makes. Wrong for this question, and
    # recognisably about the right subject.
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
    """The same question with options, when the material supports distractors.

    Returns None when it cannot find enough plausible wrong answers. That is
    the correct outcome: a multiple-choice question padded with implausible
    options tests elimination rather than knowledge, and the short-answer
    version of the same question is already available.
    """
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

    # Phrased as a selection, built from the same predicate template rather
    # than by editing the short-answer prompt. Mangling the wording produces
    # "Which of these describes rows does INNER JOIN return?", and a question
    # that reads wrongly is one a student answers by spotting the odd option
    # rather than by knowing anything.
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
    """Binary statements whose truth the source settles.

    Both polarities are generated: a true one from the topic's own claim and a
    false one attributing the neighbour's claim to it. A bank of only-false
    true/false questions teaches students to answer false.
    """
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
    """An ordered procedure the source lays out.

    Canonical order is stored as option identities, never as positions, so the
    display can be shuffled without the answer key moving.
    """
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
    """Concepts paired with what the material says each does.

    Needs at least two concepts the source defines distinctly. With one, there
    is nothing to match; with two whose definitions overlap, the pairing is
    ambiguous and the question is unmarkable.
    """
    pairs: list[tuple[str, str]] = []
    # A matching question rests on every concept it pairs, so it cites every
    # one of their pages. Citing only the topic's own page would leave most of
    # the answer key unsourced, and the support gate is right to reject that.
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
    """Every question this material could honestly be asked.

    Ordered so the most valuable kinds survive the blueprint's caps: an
    application question is worth more than a fourth recall item, and
    truncating an unordered list would drop it by accident.
    """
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
            # One form per claim. Asking the same fact as a selection and again
            # as an open answer is redundant for the student and duplicated for
            # the bank; the multiple-choice version wins where the material
            # supports distractors, because it is marked by comparison rather
            # than by rubric and costs nothing to score.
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
    """Which kinds of thinking this material can honestly be asked about.

    Decided from what the material *contains* rather than from how long it is.
    A passage laying out three numbered steps supports a procedural question
    whatever its word count, and a two-hundred-word passage that defines one
    term supports recall and nothing more. Judging by length alone is wrong in
    both directions at once - it refuses questions the source plainly supports
    and permits ones it does not.

    A source of one sentence still supports recall and nothing beyond it.
    Requesting application questions from it produces items whose answers are
    not in the course, which is precisely the hallucination the blueprint
    shortfall exists to avoid.
    """
    active = policy or get_policy()
    limits = active.generation
    words = explanatory_words(evidence)
    corpus = " ".join(result.text for result in evidence.supporting)

    skills = {SkillType.RECALL}

    # Something the material explains the reason for, rather than merely
    # states, can be asked about as understanding.
    if words >= limits.sparse_word_threshold or _PURPOSE.search(corpus):
        skills.add(SkillType.UNDERSTANDING)

    # Telling two things apart needs two things the material defines.
    named = list(topic.important_concepts) + list(topic.sibling_topic_titles) if (
        topic is not None
    ) else []
    if _siblings(evidence, named, topic.title if topic else ""):
        skills.add(SkillType.ANALYSIS)

    # An ordered procedure in the source is exactly what a procedural question
    # asks about. Its presence settles the matter; its length does not.
    if any(
        sum(1 for s in sentences(result.text) if _ORDINAL.match(s)) >= 3
        for result in evidence.supporting
    ):
        skills.add(SkillType.PROCEDURAL)

    # A worked example is what makes an application question answerable.
    if _EXAMPLE_MARKER.search(corpus) or words >= limits.application_word_threshold:
        skills.add(SkillType.APPLICATION)

    # Transfer asks a student to carry a rule to a case the material does not
    # cover. That needs both a stated rule and enough around it to be sure the
    # rule is the point, so it is the one skill still gated on volume.
    if words >= limits.application_word_threshold and SkillType.ANALYSIS in skills:
        skills.add(SkillType.TRANSFER)

    return skills


def concept_slug(topic: TopicRef) -> str:
    return slug(topic.title)
