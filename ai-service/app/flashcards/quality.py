"""The card quality gate."""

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

# "Explain normalization." is an essay prompt, not a card with an answer.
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
    """Whether the question states something before asking for it."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", question) if p.strip()]
    if len(parts) < 2:
        return False
    # Anything before the final question that reads as a statement.
    return any(not part.endswith("?") and len(part.split()) >= 3 for part in parts[:-1])


class DuplicateIndex:
    """The cards already in play, for comparison."""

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
        """The closest equivalent already present, if any."""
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
    """The text the card claims to come from."""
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
    """Decide whether one candidate may be published."""
    active = policy or get_policy()
    quality = active.quality
    reasons: list[RejectionReason] = []
    notes: list[str] = []

    question = candidate.question.strip()
    answer = candidate.answer.strip()
    question_words = question.split()
    answer_words = answer.split()

    supplementary = candidate.provenance_type is ContentProvenance.SUPPLEMENTARY

    # Its one-word answer appears in its own question, so support and leakage
    # are checked against the explanation, where the claim actually lives.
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
        # The material says two things; picking one silently is the confident answer
        # this product exists to avoid. A person decides.
        needs_review = True
        reasons.append(RejectionReason.SOURCE_CONFLICT)
        notes.append("sources disagree on this point")

    # --- 4. answer leakage --------------------------------------------------------

    if _declarative_prefix(question) and not boolean_answer:
        reasons.append(RejectionReason.ANSWER_LEAKAGE)
        notes.append("the question states the answer before asking for it")
    elif boolean_answer:
        # Nothing to leak: they still choose which of the two words is right.
        pass
    else:
        # A question naturally names its subject; penalising that rejects every card.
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
            # A restatement, or a card testing a word it already supplied.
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
    """The much lighter gate a student's own card passes."""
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
    """Which of a card's citations still point at indexed material."""
    kept = [ref for ref in refs if ref.chunk_uuid in active_chunk_uuids]
    return kept, len(refs) - len(kept)
