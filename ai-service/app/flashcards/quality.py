"""The card quality gate.

What stops a candidate becoming a card.

Most of what makes a deck good is what never reaches it. A rejected candidate
costs nothing; a published card that is ambiguous, unsupported, duplicated or
trivial costs the student the seconds they spend on it, and - far worse - a
little of their willingness to believe the rest of the deck. So the gate is
deliberately strict, and every rejection carries a stable reason code so the
mix can be watched rather than guessed at.

Eight checks, in the order that catches the worst failures soonest:

1. **Source support** - is the answer actually in the cited page? This is the
   one that matters. An unsupported answer is the product's defining failure
   and it is invisible to a student, who has no way to know the lecturer never
   said it.
2. **Provenance validity** - does the citation point at a chunk that was
   retrieved? A reference to a page nobody read is fabricated.
3. **Source reliability** - was the page read well enough to assert from?
4. **Answer leakage** - does the question contain its own answer?
5. **Focus** - is this one question or five?
6. **Clarity** - is it answerable as written?
7. **Triviality** - does answering it teach anything?
8. **Duplication** - is an equivalent card already active?

Answer leakage gets two independent checks because the statistical one alone
misses the commonest shape: a declarative sentence stating the fact, followed
by a question asking for it. That reads as a question and is a free answer.
"""

from __future__ import annotations

import re
from uuid import UUID

import structlog

from app.flashcards.policy import (
    FlashcardPolicy,
    QualityPolicy,
    get_policy,
    meets_reliability,
)
from app.flashcards.schemas import (
    CardType,
    Flashcard,
    FlashcardCandidate,
    FlashcardValidation,
    RejectionReason,
    SourceCitation,
    ValidationOutcome,
)
from app.tutor.concepts import similarity, stems
from app.tutor.schemas import ContentProvenance

logger = structlog.get_logger(__name__)


# Asking for an unbounded amount. A flashcard answers one thing.
_BROAD = re.compile(
    r"\b(everything|all\s+of\s+(?:the|its)|list\s+all|describe\s+all|"
    r"explain\s+all|discuss)\b",
    re.IGNORECASE,
)

# An instruction rather than a question. "Explain normalization." is an essay
# prompt; a card asks something with a retrievable answer.
_IMPERATIVE = re.compile(
    r"^\s*(explain|describe|discuss|outline|summarise|summarize|elaborate)\b",
    re.IGNORECASE,
)

# Several questions wearing one question mark.
_MULTI_ASK = re.compile(
    r"\b(and\s+(?:what|why|how|when|which|list|give|name)|,\s*and\s+describe)\b",
    re.IGNORECASE,
)

# A pronoun with no referent on the card.
_VAGUE_START = re.compile(r"^\s*(what is it|what does it|what are they)\b", re.I)

# Numbers and operators: the one kind of one-token answer worth a card.
_NUMERIC = re.compile(r"^[-+]?\d+(?:\.\d+)?$")


def _declarative_prefix(question: str) -> bool:
    """Whether the question states something before asking for it.

    "INNER JOIN returns matching rows. What does INNER JOIN return?" is the
    canonical leak, and no term-overlap threshold catches it reliably because
    the sentence that gives the answer away is phrased differently from the
    answer stored on the card.
    """
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", question) if p.strip()]
    if len(parts) < 2:
        return False
    # Anything before the final question that reads as a statement.
    return any(not part.endswith("?") and len(part.split()) >= 3 for part in parts[:-1])


class DuplicateIndex:
    """The cards already in play, for comparison.

    Holds both existing cards and candidates accepted earlier in the same run,
    because a generation batch can duplicate itself just as easily as it can
    duplicate what Laravel already stores.
    """

    def __init__(self, policy: QualityPolicy) -> None:
        self.policy = policy
        self._entries: list[tuple[UUID | None, set[str], set[str], CardType]] = []

    def add_card(self, card: Flashcard) -> None:
        self._entries.append(
            (card.uuid, stems(card.question), stems(card.answer), card.card_type)
        )

    def add_candidate(self, candidate: FlashcardCandidate) -> None:
        self._entries.append(
            (
                None,
                stems(candidate.question),
                stems(candidate.answer),
                candidate.card_type,
            )
        )

    def find(
        self, candidate: FlashcardCandidate
    ) -> tuple[UUID | None, float] | None:
        """The closest equivalent already present, if any.

        Two rules rather than one. A question this similar is the same question
        however the answers are worded; and a somewhat similar question with
        effectively the same answer is the same card asked differently, which
        is the case a single threshold misses.

        Meaning is not merged when it differs: a comparison card and a factual
        card about the same concept share vocabulary and have very different
        answers, so the answer similarity keeps them apart.
        """
        question_keys = stems(candidate.question)
        answer_keys = stems(candidate.answer)
        policy = self.policy

        best: tuple[UUID | None, float] | None = None
        for uuid, other_question, other_answer, _ in self._entries:
            question_similarity = similarity(question_keys, other_question)
            answer_similarity = similarity(answer_keys, other_answer)

            duplicate = question_similarity >= policy.duplicate_question_similarity or (
                question_similarity >= policy.near_duplicate_question_similarity
                and answer_similarity >= policy.duplicate_answer_similarity
            )
            if not duplicate:
                continue
            score = max(question_similarity, answer_similarity)
            if best is None or score > best[1]:
                best = (uuid, round(score, 4))
        return best


def _source_text_for(
    candidate: FlashcardCandidate, source_texts: dict[UUID, str]
) -> str:
    """The text the card claims to come from.

    Every chunk the card cites, and nothing else. Checking against the whole
    retrieval set would let a card cite page 5 while drawing its answer from
    page 12 - a fabricated citation wearing a real one's clothes. Checking
    against only one chunk is the opposite error: a comparison card honestly
    draws on two pages and cites both, and holding it to one would reject the
    most valuable card in the deck for being well sourced.
    """
    chunk_uuids = {ref.chunk_uuid for ref in candidate.source_refs}
    if candidate.source_chunk_uuid is not None:
        chunk_uuids.add(candidate.source_chunk_uuid)
    return " ".join(
        source_texts[uuid] for uuid in chunk_uuids if uuid in source_texts
    )


def validate(
    candidate: FlashcardCandidate,
    source_texts: dict[UUID, str],
    reliability: dict[UUID, str] | None = None,
    index: DuplicateIndex | None = None,
    topic_title: str = "",
    has_conflict: bool = False,
    policy: FlashcardPolicy | None = None,
) -> FlashcardValidation:
    """Decide whether one candidate may be published.

    `source_texts` maps chunk uuid to the text that was actually retrieved.
    Passing it rather than re-searching keeps one retrieval per generation run
    and makes the support check exact.
    """
    active = policy or get_policy()
    quality = active.quality
    reasons: list[RejectionReason] = []
    notes: list[str] = []

    question = candidate.question.strip()
    answer = candidate.answer.strip()
    question_words = question.split()
    answer_words = answer.split()

    supplementary = candidate.provenance_type is ContentProvenance.SUPPLEMENTARY

    # A true/false card's answer is one word, and that word appears in its own
    # question by construction. Checking "False." for source support or for
    # leakage measures the card's format rather than its content, so both
    # checks move to the explanation - which is where a misconception card
    # actually carries its claim and its correction.
    boolean_answer = answer.strip(" .").lower() in {"true", "false"}
    supported_text = candidate.explanation if boolean_answer else answer

    # --- 1. provenance ------------------------------------------------------------

    if not supplementary:
        if not candidate.source_refs:
            reasons.append(RejectionReason.INVALID_CITATION)
            notes.append("a course-grounded card must cite something")
        else:
            unknown = [
                ref
                for ref in candidate.source_refs
                if ref.chunk_uuid not in source_texts
            ]
            if unknown:
                reasons.append(RejectionReason.INVALID_CITATION)
                notes.append("cites a chunk that was not retrieved")

    # --- 2. source support --------------------------------------------------------

    source_text = _source_text_for(candidate, source_texts)
    if not supplementary:
        if not source_text:
            reasons.append(RejectionReason.UNSUPPORTED_ANSWER)
            notes.append("no source text behind the cited chunk")
        else:
            source_keys = stems(source_text)
            answer_keys = stems(supported_text)
            if boolean_answer and not candidate.explanation.strip():
                reasons.append(RejectionReason.UNSUPPORTED_ANSWER)
                notes.append("a true/false card must explain what makes it so")
            if answer_keys:
                supported = len(answer_keys & source_keys) / len(answer_keys)
                if supported < quality.minimum_answer_support:
                    reasons.append(RejectionReason.UNSUPPORTED_ANSWER)
                    notes.append(
                        f"only {supported:.0%} of the answer appears in the source"
                    )

            # The question must also be answerable from the same material.
            question_keys = stems(question) - stems(topic_title)
            if question_keys and not (question_keys & source_keys):
                reasons.append(RejectionReason.UNANSWERABLE)
                notes.append("the question asks about something the source omits")

    # --- 3. source reliability ----------------------------------------------------

    needs_review = False
    if reliability and not supplementary:
        bands = [
            reliability.get(ref.chunk_uuid, "high") for ref in candidate.source_refs
        ]
        if bands and not any(
            meets_reliability(band, quality.minimum_source_reliability)
            for band in bands
        ):
            reasons.append(RejectionReason.LOW_SOURCE_CONFIDENCE)
            notes.append("every cited page was read too poorly to assert from")

    if has_conflict:
        # Not a rejection. The material genuinely says two things, and a card
        # that picked one silently would be the confident answer this product
        # exists to avoid. A person decides.
        needs_review = True
        reasons.append(RejectionReason.SOURCE_CONFLICT)
        notes.append("sources disagree on this point")

    # --- 4. answer leakage --------------------------------------------------------

    if _declarative_prefix(question) and not boolean_answer:
        reasons.append(RejectionReason.ANSWER_LEAKAGE)
        notes.append("the question states the answer before asking for it")
    elif boolean_answer:
        # Nothing to leak: the student still has to decide which of the two
        # words the question offers is the right one.
        pass
    else:
        # Terms shared with the topic name do not count: a question naturally
        # names its subject, and penalising that would reject every good card.
        answer_keys = stems(answer) - stems(topic_title)
        if answer_keys:
            shared = len(answer_keys & stems(question)) / len(answer_keys)
            if shared > quality.maximum_answer_leakage:
                reasons.append(RejectionReason.ANSWER_LEAKAGE)
                notes.append(f"{shared:.0%} of the answer is already in the question")

    # --- 5. focus -----------------------------------------------------------------

    if _BROAD.search(question) or _MULTI_ASK.search(question):
        reasons.append(RejectionReason.TOO_BROAD)
        notes.append("asks for more than one card's worth")
    elif _IMPERATIVE.match(question) and not question.endswith("?"):
        reasons.append(RejectionReason.TOO_BROAD)
        notes.append("an essay instruction rather than a question")
    if len(answer_words) > quality.maximum_answer_words:
        reasons.append(RejectionReason.TOO_BROAD)
        notes.append(f"the answer runs to {len(answer_words)} words")

    # --- 6. clarity ---------------------------------------------------------------

    if len(question_words) < quality.minimum_question_words:
        reasons.append(RejectionReason.AMBIGUOUS_QUESTION)
        notes.append("too short to be a clear question")
    if len(question_words) > quality.maximum_question_words:
        reasons.append(RejectionReason.AMBIGUOUS_QUESTION)
        notes.append("too long to read as one question")
    if _VAGUE_START.match(question):
        reasons.append(RejectionReason.AMBIGUOUS_QUESTION)
        notes.append("the question's subject is a pronoun with no referent")
    if not question.endswith("?"):
        reasons.append(RejectionReason.AMBIGUOUS_QUESTION)
        notes.append("not phrased as a question")

    # --- 7. answer consistency and triviality -------------------------------------

    if len(answer_words) < quality.minimum_answer_words or not answer.strip(" ."):
        reasons.append(RejectionReason.ANSWER_INCONSISTENT)
        notes.append("no answer")
    else:
        answer_only = stems(answer) - stems(question)
        numeric = bool(_NUMERIC.match(answer.strip(" .")))
        boolean = answer.strip(" .").lower() in {"true", "false"}
        if not answer_only and not numeric and not boolean:
            # The answer says nothing the question did not. Either it is a
            # restatement or the card is testing a word it already supplied.
            reasons.append(RejectionReason.TOO_TRIVIAL)
            notes.append("the answer adds nothing to the question")

    # --- 8. duplication -----------------------------------------------------------

    duplicate_of: UUID | None = None
    similarity = 0.0
    if index is not None:
        found = index.find(candidate)
        if found is not None:
            duplicate_of, similarity = found
            reasons.append(RejectionReason.DUPLICATE)
            notes.append(f"equivalent to an existing card ({similarity:.0%})")

    # --- verdict ------------------------------------------------------------------

    hard_failures = [
        reason for reason in reasons if reason is not RejectionReason.SOURCE_CONFLICT
    ]
    if hard_failures:
        outcome = ValidationOutcome.REJECTED
    elif needs_review:
        outcome = ValidationOutcome.NEEDS_REVIEW
    else:
        outcome = ValidationOutcome.VALID

    validation = FlashcardValidation(
        outcome=outcome,
        reasons=reasons,
        notes=notes,
        duplicate_of_uuid=duplicate_of,
        similarity=similarity,
    )

    if outcome is not ValidationOutcome.VALID:
        logger.info(
            "flashcards.candidate_rejected"
            if outcome is ValidationOutcome.REJECTED
            else "flashcards.candidate_needs_review",
            card_type=candidate.card_type.value,
            reasons=[r.value for r in reasons],
        )
    return validation


def validate_personal(
    question: str, answer: str, policy: FlashcardPolicy | None = None
) -> FlashcardValidation:
    """The much lighter gate a student's own card passes.

    A personal card is the student's to write. It is checked for being a usable
    card at all - a question, an answer, not an essay prompt - and nothing
    more. Holding someone's own mnemonic to a source-support standard would be
    both impossible and rude, and the card is labelled so nothing downstream
    mistakes it for course evidence.
    """
    active = policy or get_policy()
    quality = active.quality
    reasons: list[RejectionReason] = []
    notes: list[str] = []

    if len(question.split()) < 2:
        reasons.append(RejectionReason.AMBIGUOUS_QUESTION)
        notes.append("too short to be a question")
    if not answer.strip():
        reasons.append(RejectionReason.ANSWER_INCONSISTENT)
        notes.append("no answer")
    if len(answer.split()) > quality.maximum_answer_words * 2:
        reasons.append(RejectionReason.TOO_BROAD)
        notes.append("longer than a card can usefully hold")

    return FlashcardValidation(
        outcome=ValidationOutcome.REJECTED if reasons else ValidationOutcome.VALID,
        reasons=reasons,
        notes=notes,
    )


def citations_resolve(
    refs: list[SourceCitation], active_chunk_uuids: set[UUID]
) -> tuple[list[SourceCitation], int]:
    """Which of a card's citations still point at indexed material.

    Returns the surviving references and how many were dropped. A card that
    loses some of its sources but keeps one is still grounded; a card that
    loses all of them has stopped being course-backed, whatever it still says.
    """
    kept = [ref for ref in refs if ref.chunk_uuid in active_chunk_uuids]
    return kept, len(refs) - len(kept)
