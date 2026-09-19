"""Finding what a source can be asked about.

Turning a passage into candidate questions, by reading it rather than by
knowing the subject.

Every candidate here is derived from a sentence the lecturer wrote. The
question is that sentence's subject and verb turned into an interrogative; the
answer is the rest of the sentence. That construction is deliberately
mechanical, and it is what makes the central product rule hold by construction
rather than by tuning: a source teaching only addition cannot produce a
multiplication card, because there is no multiplication sentence to turn into
one.

The cost is that the questions read plainly. "What does INNER JOIN return?"
rather than something a good tutor might phrase more invitingly. That trade is
the right way round - a plain question backed by the lecturer's own sentence is
worth more to a student than a well-phrased one backed by a model's general
knowledge of databases - and a generation provider can improve the phrasing
later behind the same quality gate.

Two design choices are worth naming:

**Card types come from sentence shape, not from a quota.** A source with an
ordered procedure yields a PROCEDURAL card; one defining two neighbouring
concepts yields COMPARISON and MISCONCEPTION cards. Asking for "two of each
type" would produce types the material cannot support, which is exactly how
decks fill up with questions that have no answer in the course.

**Nothing here decides what is published.** These are candidates. Every one of
them goes through the quality gate, and most of what makes a deck good is what
that gate throws away.
"""

from __future__ import annotations

import re

import structlog

from app.flashcards.policy import FlashcardPolicy, get_policy
from app.flashcards.schemas import (
    CardDifficulty,
    CardType,
    FlashcardCandidate,
    SourceCitation,
)
from app.retrieval.search import SearchResult
from app.tutor.concepts import (
    defining_sentence,
    sentences,
    slug,
    split_predicate,
    stems,
)
from app.tutor.evidence import TopicEvidence
from app.tutor.schemas import ContentProvenance

logger = structlog.get_logger(__name__)


# A purpose clause turns a definition into a conceptual question: not what the
# thing is, but why it is done. These are the cards that separate understanding
# from vocabulary.
_PURPOSE = re.compile(
    r"\b(?:so\s+that|in\s+order\s+to|to\s+ensure|to\s+reduce|to\s+avoid|"
    r"because|which\s+allows|allowing)\b",
    re.IGNORECASE,
)

# An ordered procedure. Anchored to the start of a sentence, because that is
# where a step marker actually appears - and because matching mid-sentence
# treats "Applying second normal form proceeds in order" as a step and then
# strips the word "second" out of the topic's own name.
_ORDINAL = re.compile(
    r"^\s*(first|second|secondly|third|thirdly|next|then|finally|"
    r"step\s+\d+|\d+[.)])\b[,:]?\s*",
    re.IGNORECASE,
)

# Arithmetic and other stated equalities: the one place a fact is small enough
# to be its own card without being trivial.
_EQUALITY = re.compile(r"(\d+\s*[+\-*/x×]\s*\d+)\s*=\s*(-?\d+(?:\.\d+)?)")

# A source's own worked example.
_EXAMPLE_MARKER = re.compile(
    r"\b(for example|for instance|e\.?g\.?|consider|suppose)\b", re.IGNORECASE
)

# Slide furniture. A heading is not a claim, and "what is the title of this
# slide" is the emptiest card a generator can produce.
_FURNITURE = re.compile(
    r"^\s*(week\s+\d+|lecture\s+\d+|slide\s+\d+|chapter\s+\d+|outline|agenda|"
    r"contents|summary|introduction|overview|references)\b",
    re.IGNORECASE,
)

# Words that cannot start a useful answer on their own.
_WEAK_ANSWER_START = re.compile(r"^(it|this|that|they|these|those|he|she)\b", re.I)


def _head_noun(text: str) -> str:
    """The first content word of an object phrase, for a natural question.

    "rows where the join condition matches" -> "rows", giving "What rows does
    an INNER JOIN return?" rather than the flatter "What does INNER JOIN
    return?".
    """
    for token in re.findall(r"[A-Za-z][A-Za-z0-9_-]*", text):
        lowered = token.lower()
        if lowered in {"a", "an", "the", "only", "all", "any", "every", "no"}:
            continue
        return lowered
    return ""


def _clean(text: str) -> str:
    return " ".join(text.split()).strip(" .;:,")


def _is_furniture(sentence: str) -> bool:
    """Whether a line is slide scaffolding rather than course content."""
    if _FURNITURE.match(sentence.strip()):
        return True
    # A bare heading: a few words, no verb, no full stop.
    words = sentence.split()
    return len(words) <= 3 and not sentence.rstrip().endswith((".", "?", "!"))


def _citation(result: SearchResult) -> SourceCitation:
    return SourceCitation.from_search_result(result)


def _difficulty_for(card_type: CardType) -> CardDifficulty:
    """How much retrieval effort this kind of card asks for.

    A property of the question, not of the person answering it.
    """
    return {
        CardType.FACTUAL: CardDifficulty.EASY,
        CardType.MISCONCEPTION: CardDifficulty.MEDIUM,
        CardType.CONCEPTUAL: CardDifficulty.MEDIUM,
        CardType.PROCEDURAL: CardDifficulty.MEDIUM,
        CardType.COMPARISON: CardDifficulty.HARD,
        CardType.APPLICATION: CardDifficulty.HARD,
    }[card_type]


def _candidate(
    question: str,
    answer: str,
    card_type: CardType,
    result: SearchResult,
    sentence: str,
    topic_title: str,
    explanation: str = "",
    provenance: ContentProvenance = ContentProvenance.COURSE_SOURCE,
) -> FlashcardCandidate:
    return FlashcardCandidate(
        question=_clean(question) + ("" if question.rstrip().endswith("?") else "?"),
        answer=_clean(answer).rstrip(".") + ".",
        explanation=_clean(explanation),
        card_type=card_type,
        difficulty=_difficulty_for(card_type),
        provenance_type=provenance,
        source_refs=[_citation(result)],
        source_sentence=sentence,
        source_chunk_uuid=result.chunk_uuid,
        # Stable across regenerations: the same claim read from the same place
        # produces the same key, which is what lets a student's edit survive a
        # regeneration instead of being duplicated by it.
        origin_key=(
            f"{slug(topic_title)}:{card_type.value}:{slug(_clean(answer))[:60]}"
        ),
    )


# --- per-sentence extraction ------------------------------------------------------


def _from_definition(
    sentence: str, topic_title: str, result: SearchResult
) -> FlashcardCandidate | None:
    """The main case: a sentence stating what something does."""
    parts = split_predicate(sentence, topic_title)
    if parts is None:
        return None
    _, template, answer = parts

    head = _head_noun(answer)
    # Only use the head noun when the phrasing needs it; "What is X?" reads
    # worse with one inserted.
    head_prefix = f"{head} " if "{head}" in template and head else ""
    question = template.format(subject=topic_title, head=head_prefix)

    card_type = CardType.CONCEPTUAL if _PURPOSE.search(answer) else CardType.FACTUAL
    return _candidate(
        question, answer, card_type, result, sentence, topic_title
    )


def _from_acronym(
    sentence: str, result: SearchResult, topic_title: str
) -> FlashcardCandidate | None:
    """An expansion the source spells out.

    Deliberately produces one card for the whole expansion rather than one per
    letter. The letter-by-letter deck is the specification's own example of a
    generator producing volume instead of value.
    """
    match = re.search(
        r"\b([A-Z]{2,8})\b\s+stands\s+for\s+(.+)", sentence, re.IGNORECASE
    )
    if match is None:
        return None
    acronym, expansion = match.group(1), match.group(2)
    return _candidate(
        f"What does {acronym} stand for?",
        expansion,
        CardType.FACTUAL,
        result,
        sentence,
        topic_title,
    )


def _from_equality(
    sentence: str, result: SearchResult, topic_title: str
) -> list[FlashcardCandidate]:
    """Stated arithmetic.

    The only kind of one-token answer worth a card, and the reason the answer
    length floor allows it.
    """
    found = []
    for expression, value in _EQUALITY.findall(sentence):
        expression = _clean(expression)
        found.append(
            _candidate(
                f"What is {expression}?",
                value,
                CardType.FACTUAL,
                result,
                sentence,
                topic_title,
            )
        )
    return found


def _from_purpose(
    sentence: str, topic_title: str, result: SearchResult
) -> FlashcardCandidate | None:
    """Why something is done, when the source says why."""
    match = _PURPOSE.search(sentence)
    if match is None:
        return None
    reason = sentence[match.end() :].strip()
    if len(reason.split()) < 3:
        return None
    if stems(topic_title) and not (stems(topic_title) & stems(sentence)):
        return None
    return _candidate(
        f"Why is {topic_title} used?",
        reason,
        CardType.CONCEPTUAL,
        result,
        sentence,
        topic_title,
    )


def _from_procedure(
    text: str, topic_title: str, result: SearchResult
) -> FlashcardCandidate | None:
    """An ordered process the source lays out."""
    steps = [s for s in sentences(text) if _ORDINAL.search(s)]
    if len(steps) < 2:
        return None
    first = _clean(re.sub(_ORDINAL, "", steps[0], count=1))
    if len(first.split()) < 3:
        return None
    return _candidate(
        f"What is the first step when applying {topic_title}?",
        first,
        CardType.PROCEDURAL,
        result,
        steps[0],
        topic_title,
        explanation="The remaining steps follow in the order your materials give.",
    )


def _from_example(
    text: str, topic_title: str, result: SearchResult
) -> FlashcardCandidate | None:
    """The source's own worked example, turned into an application card."""
    for sentence in sentences(text):
        if not _EXAMPLE_MARKER.search(sentence):
            continue
        body = _clean(re.sub(_EXAMPLE_MARKER, "", sentence, count=1))
        if len(body.split()) < 6:
            continue
        # Split the setup from the outcome so the question can pose one and ask
        # for the other, rather than showing both.
        split = re.split(r"\b(returns?|gives?|yields?|produces?|results? in)\b",
                         body, maxsplit=1, flags=re.IGNORECASE)
        if len(split) < 3:
            continue
        setup, verb, outcome = split[0].strip(), split[1], split[2].strip()
        if len(outcome.split()) < 2:
            continue
        return _candidate(
            f"In your materials' example, {setup} - what does this {verb.lower()}?",
            outcome,
            CardType.APPLICATION,
            result,
            sentence,
            topic_title,
        )
    return None


# --- cross-concept extraction -----------------------------------------------------


def _sibling_definitions(
    evidence: TopicEvidence, names: list[str], topic_title: str
) -> list[tuple[str, str, SearchResult]]:
    """Neighbouring concepts the same material defines.

    Strict name matching, for the reason Phase 5 learned the hard way: "INNER
    JOIN" and "LEFT JOIN" share the word "join", and a loose match compares a
    definition with itself.
    """
    found: list[tuple[str, str, SearchResult]] = []
    topic_keys = stems(topic_title)
    for name in names:
        cleaned = name.strip()
        if not cleaned or stems(cleaned) == topic_keys:
            continue
        for result in evidence.supporting:
            sentence = defining_sentence(result.text, cleaned, strict=True)
            if sentence and len(sentence.split()) >= 6:
                found.append((cleaned, sentence, result))
                break
    return found


def _comparison_and_misconception(
    topic_title: str,
    own_sentence: str,
    own_result: SearchResult,
    siblings: list[tuple[str, str, SearchResult]],
) -> list[FlashcardCandidate]:
    """Cards that turn on telling two things apart.

    The most valuable cards a course deck can contain, and the ones a generator
    working from a single passage never produces. They exist here only when the
    material defines both concepts, so the distinction being tested is the
    course's own.
    """
    candidates: list[FlashcardCandidate] = []
    for name, sentence, result in siblings[:2]:
        contrast = sentence[0].lower() + sentence[1:] if sentence else sentence
        comparison = _candidate(
            f"What is the main difference between {topic_title} and {name}?",
            f"{own_sentence} By contrast, {contrast}",
            CardType.COMPARISON,
            own_result,
            own_sentence,
            topic_title,
            explanation=(
                f"Both are described in your materials: {result.citation()}."
            ),
        )
        # A comparison draws on two pages and must cite both. Citing only the
        # topic's own page would leave half the answer unsourced, and the
        # support gate is right to reject that.
        comparison.source_refs = [_citation(own_result), _citation(result)]
        candidates.append(comparison)

        # A misconception card asserts the *sibling's* behaviour of this topic
        # and asks the student to reject it. The answer is False plus the
        # correction, both from the material.
        sibling_parts = split_predicate(sentence, name)
        if sibling_parts is None:
            continue
        _, _, sibling_object = sibling_parts
        claim = _clean(sibling_object)
        if len(claim.split()) < 3 or len(claim.split()) > 18:
            continue
        # Attributed to the sibling's sentence, because that is the claim
        # being tested. Both pages are cited: the misconception comes from one
        # and the correction from the other, and a student checking either
        # should land somewhere that says what the card says.
        misconception = _candidate(
            f"True or false: {topic_title} gives {claim}",
            "False.",
            CardType.MISCONCEPTION,
            result,
            sentence,
            topic_title,
            explanation=f"That describes {name}. {own_sentence}",
        )
        misconception.source_refs = [
            _citation(own_result),
            _citation(result),
        ]
        candidates.append(misconception)
    return candidates


# --- the entry point --------------------------------------------------------------


def build_candidates(
    evidence: TopicEvidence,
    topic_title: str,
    important_concepts: list[str] | None = None,
    sibling_titles: list[str] | None = None,
    policy: FlashcardPolicy | None = None,
) -> list[FlashcardCandidate]:
    """Every question this material could honestly be asked.

    Ordered so that the most valuable kinds survive the per-type caps applied
    later: a comparison card is worth more than a fourth factual recall, and
    truncating an unordered list would drop it by accident.
    """
    active = policy or get_policy()
    limits = active.generation
    concepts = [c for c in (important_concepts or []) if c.strip()]
    siblings = list(sibling_titles or []) + concepts

    candidates: list[FlashcardCandidate] = []
    per_sentence: dict[str, int] = {}
    per_chunk: dict[str, int] = {}

    def accept(candidate: FlashcardCandidate) -> None:
        sentence_key = _clean(candidate.source_sentence).lower()
        chunk_key = str(candidate.source_chunk_uuid)
        if per_sentence.get(sentence_key, 0) >= limits.max_cards_per_sentence:
            return
        if per_chunk.get(chunk_key, 0) >= limits.max_cards_per_chunk:
            return
        per_sentence[sentence_key] = per_sentence.get(sentence_key, 0) + 1
        per_chunk[chunk_key] = per_chunk.get(chunk_key, 0) + 1
        candidates.append(candidate)

    # The topic's own definition first: the card most worth having.
    own_sentence, own_result = "", None
    for result in evidence.supporting:
        sentence = defining_sentence(result.text, topic_title)
        if sentence and not _is_furniture(sentence):
            own_sentence, own_result = sentence, result
            break

    if own_sentence and own_result is not None:
        primary = _from_definition(own_sentence, topic_title, own_result)
        if primary is not None:
            accept(primary)

    # Then whatever else each passage states.
    for result in evidence.supporting:
        for sentence in sentences(result.text):
            if _is_furniture(sentence):
                continue
            acronym = _from_acronym(sentence, result, topic_title)
            if acronym is not None:
                accept(acronym)
            for equality in _from_equality(sentence, result, topic_title):
                accept(equality)
            purpose = _from_purpose(sentence, topic_title, result)
            if purpose is not None:
                accept(purpose)
            if sentence != own_sentence:
                other = _from_definition(sentence, topic_title, result)
                if other is not None:
                    accept(other)

        procedure = _from_procedure(result.text, topic_title, result)
        if procedure is not None:
            accept(procedure)
        example = _from_example(result.text, topic_title, result)
        if example is not None:
            accept(example)

    # Cross-concept cards last to build, first in value.
    if own_sentence and own_result is not None:
        found = _sibling_definitions(evidence, siblings, topic_title)
        for candidate in _comparison_and_misconception(
            topic_title, own_sentence, own_result, found
        ):
            accept(candidate)

    logger.info(
        "flashcards.candidates_built",
        topic=topic_title,
        supporting_chunks=len(evidence.supporting),
        candidates=len(candidates),
        types=sorted({c.card_type.value for c in candidates}),
    )
    return candidates


def explanatory_words(evidence: TopicEvidence) -> int:
    """How much the supporting material actually says.

    Used to decide how many cards a topic can honestly support. A topic with
    one sentence behind it gets two cards, not ten.
    """
    return sum(
        result.word_count or len(result.text.split())
        for result in evidence.supporting
    )


def has_weak_answer_start(answer: str) -> bool:
    """Whether an answer opens with a pronoun with no referent on the card.

    "It returns matching rows" is a fine sentence in a paragraph and a poor
    flashcard answer, because the card does not contain what "it" was.
    """
    return bool(_WEAK_ANSWER_START.match(answer.strip()))
