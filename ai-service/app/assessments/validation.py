"""The question quality gate."""

from __future__ import annotations

import re
from uuid import UUID

import structlog

from app.assessments.policy import AssessmentPolicy, get_policy, meets_reliability
from app.assessments.schemas import (
    CheckOutcome,
    CheckResult,
    Difficulty,
    QualityConfidence,
    Question,
    QuestionCandidate,
    QuestionType,
    QuestionValidation,
    RejectionReason,
    SkillType,
    TopicRef,
    ValidationCheck,
    ValidationStatus,
)
from app.course_intelligence.injection import looks_like_instruction
from app.tutor.concepts import similarity, split_predicate, stems
from app.tutor.schemas import ContentProvenance

logger = structlog.get_logger(__name__)

# "What about normalization?" has many defensible answers and keys one.
_VAGUE_PROMPT = re.compile(
    r"^\s*(what about|tell me about|discuss|anything about)\b", re.IGNORECASE
)

# Asking for an unbounded amount.
_BROAD = re.compile(
    r"\b(everything|all\s+of\s+(?:the|its)|list\s+all|describe\s+all)\b",
    re.IGNORECASE,
)

# Several questions wearing one question mark.
_MULTI_ASK = re.compile(
    r"\b(and\s+(?:what|why|how|when|which|list|give|name)|,\s*and\s+describe)\b",
    re.IGNORECASE,
)

# A scenario that refers to something it does not contain.
_DANGLING_REFERENCE = re.compile(
    r"\b(the (?:above|following|previous) (?:table|diagram|figure|code|example)|"
    r"as shown|see (?:above|below))\b",
    re.IGNORECASE,
)

_NUMERIC = re.compile(r"^[-+]?\d+(?:\.\d+)?$")


class QuestionBank:
    """Questions already in play, for the duplicate check."""

    def __init__(self, policy: AssessmentPolicy) -> None:
        self.policy = policy
        self._entries: list[tuple[UUID | None, set[str], set[str], str]] = []

    def add_question(self, question: Question) -> None:
        self._entries.append(
            (
                question.uuid,
                stems(question.prompt),
                stems(question.expected_answer),
                question.fingerprint,
            )
        )

    def add_candidate(self, candidate: QuestionCandidate) -> None:
        self._entries.append(
            (
                None,
                stems(candidate.prompt),
                stems(candidate.expected_answer),
                candidate.fingerprint,
            )
        )

    def find(self, candidate: QuestionCandidate) -> tuple[UUID | None, float] | None:
        """The closest equivalent already present, if any."""
        quality = self.policy.quality
        prompt_keys = stems(candidate.prompt)
        answer_keys = stems(candidate.expected_answer)

        best: tuple[UUID | None, float] | None = None
        for uuid, other_prompt, other_answer, other_fingerprint in self._entries:
            if candidate.fingerprint and candidate.fingerprint == other_fingerprint:
                return (uuid, 1.0)

            prompt_similarity = similarity(prompt_keys, other_prompt)
            answer_similarity = similarity(answer_keys, other_answer)
            duplicate = (
                prompt_similarity >= quality.duplicate_prompt_similarity
                or (
                    prompt_similarity >= quality.near_duplicate_prompt_similarity
                    and answer_similarity >= quality.duplicate_answer_similarity
                )
            )
            if not duplicate:
                continue
            score = max(prompt_similarity, answer_similarity)
            if best is None or score > best[1]:
                best = (uuid, round(score, 4))
        return best


def _cited_text(
    candidate: QuestionCandidate, source_texts: dict[UUID, str]
) -> str:
    """The text the question claims to rest on: its citations, and nothing else."""
    chunk_uuids = {ref.chunk_uuid for ref in candidate.source_refs}
    if candidate.source_chunk_uuid is not None:
        chunk_uuids.add(candidate.source_chunk_uuid)
    return " ".join(
        source_texts[uuid] for uuid in chunk_uuids if uuid in source_texts
    )


def _support(answer: str, source_text: str) -> float:
    """Share of an answer's topical terms the source actually contains."""
    answer_keys = stems(answer)
    if not answer_keys:
        return 0.0
    return len(answer_keys & stems(source_text)) / len(answer_keys)


# Two options differing in any of them make different claims.
_POLARITY_WORDS = frozenset(
    "both either all every only no not never none without matching unmatched "
    "included excluded one two left right".split()
)


def _polarity(text: str) -> frozenset[str]:
    """The quantifier and negation words a statement uses."""
    return frozenset(
        word for word in re.findall(r"[a-z]+", text.lower())
        if word in _POLARITY_WORDS
    )


def _declarative_prefix(prompt: str) -> bool:
    """Whether the prompt states something before asking for it."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", prompt) if p.strip()]
    if len(parts) < 2:
        return False
    return any(
        not part.endswith("?") and len(part.split()) >= 3 for part in parts[:-1]
    )


def _competing_answers(
    candidate: QuestionCandidate, source_texts: dict[UUID, str], subject: str
) -> int:
    """How many *other* defensible answers the source offers this prompt."""
    from app.tutor.concepts import sentences

    own = split_predicate(candidate.source_sentence, subject)
    if own is None:
        return 0
    template = own[1]

    key_keys = stems(candidate.expected_answer)
    distinct: list[set[str]] = []

    for text in source_texts.values():
        for sentence in sentences(text):
            parts = split_predicate(sentence, subject)
            if parts is None or parts[1] != template:
                continue
            claim_keys = stems(parts[2])
            if not claim_keys:
                continue
            # A restatement of the key is not a competing answer.
            if similarity(claim_keys, key_keys) > 0.55:
                continue
            if any(similarity(claim_keys, seen) > 0.55 for seen in distinct):
                continue
            distinct.append(claim_keys)
    return len(distinct)


def validate(
    candidate: QuestionCandidate,
    topic: TopicRef,
    source_texts: dict[UUID, str],
    reliability: dict[UUID, str] | None = None,
    bank: QuestionBank | None = None,
    has_conflict: bool = False,
    supportable_skills: set[SkillType] | None = None,
    policy: AssessmentPolicy | None = None,
) -> QuestionValidation:
    """Run every check and decide whether this question may be delivered."""
    active = policy or get_policy()
    quality = active.quality
    checks: list[CheckResult] = []
    reasons: list[RejectionReason] = []

    prompt = candidate.prompt.strip()
    answer = candidate.expected_answer.strip()
    prompt_words = prompt.split()
    answer_words = answer.split()
    supplementary = candidate.provenance_type is ContentProvenance.SUPPLEMENTARY

    def record(check: ValidationCheck, outcome: CheckOutcome, detail: str = "") -> None:
        checks.append(CheckResult(check=check, outcome=outcome, detail=detail))

    def fail(
        check: ValidationCheck, reason: RejectionReason, detail: str
    ) -> None:
        record(check, CheckOutcome.FAIL, detail)
        if reason not in reasons:
            reasons.append(reason)

    # Fine for a number or a boolean, and the support checks need to know which.
    boolean_answer = answer.strip(" .").lower() in {"true", "false"}
    numeric_answer = bool(_NUMERIC.match(answer.strip(" .")))
    cited_text = _cited_text(candidate, source_texts)

    # --- 1. citation --------------------------------------------------------------

    if supplementary:
        record(ValidationCheck.CITATION, CheckOutcome.SKIPPED, "supplementary")
    elif not candidate.source_refs:
        fail(
            ValidationCheck.CITATION,
            RejectionReason.INVALID_CITATION,
            "a course-grounded question must cite something",
        )
    else:
        unknown = [
            ref
            for ref in candidate.source_refs
            if ref.chunk_uuid not in source_texts
        ]
        if unknown:
            fail(
                ValidationCheck.CITATION,
                RejectionReason.INVALID_CITATION,
                "cites a chunk that was not retrieved",
            )
        else:
            # A real reference to the wrong page is worse than none.
            checked = candidate.explanation if boolean_answer else answer
            useless = [
                ref
                for ref in candidate.source_refs
                if _support(checked, source_texts.get(ref.chunk_uuid, "")) < 0.3
            ]
            if useless and len(useless) == len(candidate.source_refs):
                fail(
                    ValidationCheck.CITATION,
                    RejectionReason.INVALID_CITATION,
                    "the cited page does not contain this answer",
                )
            elif useless:
                record(
                    ValidationCheck.CITATION,
                    CheckOutcome.WARN,
                    "one citation does not carry the answer",
                )
            else:
                record(ValidationCheck.CITATION, CheckOutcome.PASS)

    # --- 2. source support --------------------------------------------------------

    if supplementary:
        record(ValidationCheck.SOURCE_SUPPORT, CheckOutcome.SKIPPED, "supplementary")
    elif not cited_text:
        fail(
            ValidationCheck.SOURCE_SUPPORT,
            RejectionReason.UNSUPPORTED_ANSWER,
            "no source text behind the citations",
        )
    else:
        # One word, so its claim lives in the explanation, where support must be.
        checked = candidate.explanation if boolean_answer else answer
        support = _support(checked, cited_text)
        if boolean_answer and not candidate.explanation.strip():
            fail(
                ValidationCheck.SOURCE_SUPPORT,
                RejectionReason.UNSUPPORTED_ANSWER,
                "a true/false question must explain what makes it so",
            )
        elif numeric_answer and answer.strip(" .") in cited_text:
            record(ValidationCheck.SOURCE_SUPPORT, CheckOutcome.PASS, "stated value")
        elif support < quality.minimum_answer_support:
            fail(
                ValidationCheck.SOURCE_SUPPORT,
                RejectionReason.UNSUPPORTED_ANSWER,
                f"only {support:.0%} of the answer appears in the cited source",
            )
        else:
            record(ValidationCheck.SOURCE_SUPPORT, CheckOutcome.PASS)

    # --- 3. source reliability ----------------------------------------------------

    if reliability and not supplementary and candidate.source_refs:
        bands = [
            reliability.get(ref.chunk_uuid, "high") for ref in candidate.source_refs
        ]
        if not any(
            meets_reliability(band, quality.minimum_source_reliability)
            for band in bands
        ):
            fail(
                ValidationCheck.SOURCE_SUPPORT,
                RejectionReason.LOW_SOURCE_CONFIDENCE,
                "every cited page was read too poorly to key an answer from",
            )

    # --- 4. answerability ---------------------------------------------------------

    if not answer:
        fail(
            ValidationCheck.ANSWERABILITY,
            RejectionReason.UNANSWERABLE,
            "no expected answer",
        )
    elif supplementary:
        record(ValidationCheck.ANSWERABILITY, CheckOutcome.SKIPPED, "supplementary")
    else:
        prompt_keys = stems(prompt) - stems(topic.title)
        if prompt_keys and not (prompt_keys & stems(cited_text)):
            fail(
                ValidationCheck.ANSWERABILITY,
                RejectionReason.UNANSWERABLE,
                "the prompt asks about something the source omits",
            )
        else:
            record(ValidationCheck.ANSWERABILITY, CheckOutcome.PASS)

    # --- 5. completeness ----------------------------------------------------------

    if len(prompt_words) < quality.minimum_prompt_words:
        fail(
            ValidationCheck.COMPLETENESS,
            RejectionReason.INCOMPLETE,
            "too short to be a complete question",
        )
    elif len(prompt_words) > quality.maximum_prompt_words:
        fail(
            ValidationCheck.COMPLETENESS,
            RejectionReason.INCOMPLETE,
            "too long to read as one question",
        )
    elif _DANGLING_REFERENCE.search(prompt) and candidate.question_type in {
        QuestionType.SCENARIO,
        QuestionType.WORKED,
        QuestionType.CODE_OUTPUT,
    }:
        # Referring to "the table above" when there is none is invisibly unanswerable.
        fail(
            ValidationCheck.COMPLETENESS,
            RejectionReason.INCOMPLETE,
            "refers to material the question does not contain",
        )
    elif candidate.question_type is QuestionType.MULTIPLE_CHOICE and len(
        candidate.options
    ) < quality.minimum_options:
        fail(
            ValidationCheck.COMPLETENESS,
            RejectionReason.INCOMPLETE,
            f"only {len(candidate.options)} options",
        )
    else:
        record(ValidationCheck.COMPLETENESS, CheckOutcome.PASS)

    # --- 6. expected answer -------------------------------------------------------

    if candidate.question_type in {
        QuestionType.MULTIPLE_CHOICE,
        QuestionType.TRUE_FALSE,
    }:
        correct = [option for option in candidate.options if option.is_correct]
        if len(correct) != 1:
            fail(
                ValidationCheck.EXPECTED_ANSWER,
                RejectionReason.MULTIPLE_CORRECT_OPTIONS
                if len(correct) > 1
                else RejectionReason.WRONG_ANSWER_KEY,
                f"{len(correct)} options are keyed correct",
            )
        else:
            record(ValidationCheck.EXPECTED_ANSWER, CheckOutcome.PASS)
    elif candidate.question_type is QuestionType.SHORT_ANSWER:
        if candidate.rubric is None or not candidate.rubric.required_criteria:
            fail(
                ValidationCheck.EXPECTED_ANSWER,
                RejectionReason.WRONG_ANSWER_KEY,
                "a short answer needs a rubric with something required in it",
            )
        else:
            record(ValidationCheck.EXPECTED_ANSWER, CheckOutcome.PASS)
    elif len(answer_words) > quality.maximum_answer_words:
        fail(
            ValidationCheck.EXPECTED_ANSWER,
            RejectionReason.WRONG_ANSWER_KEY,
            f"the expected answer runs to {len(answer_words)} words",
        )
    else:
        record(ValidationCheck.EXPECTED_ANSWER, CheckOutcome.PASS)

    # --- 7. ambiguity -------------------------------------------------------------

    if _VAGUE_PROMPT.match(prompt) or _BROAD.search(prompt) or _MULTI_ASK.search(
        prompt
    ):
        fail(
            ValidationCheck.AMBIGUITY,
            RejectionReason.AMBIGUOUS,
            "the prompt does not settle what is being asked",
        )
    elif candidate.question_type is QuestionType.MULTIPLE_CHOICE:
        ambiguous = False
        texts = [(option.text, option.is_correct) for option in candidate.options]
        for index, (text, is_correct) in enumerate(texts):
            for other, other_correct in texts[index + 1 :]:
                overlap = similarity(stems(text), stems(other))
                if overlap <= quality.maximum_distractor_similarity:
                    continue
                if not (is_correct or other_correct):
                    continue
                # The best distractor here; rejecting it discards the one option
                # a student who half understands the rule would pick.
                if _polarity(text) != _polarity(other):
                    continue
                ambiguous = True
        if ambiguous:
            fail(
                ValidationCheck.AMBIGUITY,
                RejectionReason.AMBIGUOUS,
                "a distractor is too close to the key to be wrong",
            )
        else:
            record(ValidationCheck.AMBIGUITY, CheckOutcome.PASS)
    elif candidate.question_type is QuestionType.SHORT_ANSWER and not supplementary:
        competing = _competing_answers(candidate, source_texts, topic.title)
        if competing >= 1:
            # Restatements are already excluded, so one competing answer is enough.
            fail(
                ValidationCheck.AMBIGUITY,
                RejectionReason.AMBIGUOUS,
                f"the source answers this {competing + 1} different ways",
            )
        else:
            record(ValidationCheck.AMBIGUITY, CheckOutcome.PASS)
    else:
        record(
            ValidationCheck.AMBIGUITY,
            CheckOutcome.SKIPPED,
            "not applicable to this question type",
        )

    # --- 8. answer leakage --------------------------------------------------------

    if boolean_answer:
        # Nothing to leak: they still choose which of the two words is right.
        record(ValidationCheck.ANSWER_LEAKAGE, CheckOutcome.SKIPPED, "true/false")
    elif _declarative_prefix(prompt):
        fail(
            ValidationCheck.ANSWER_LEAKAGE,
            RejectionReason.ANSWER_LEAKAGE,
            "the prompt states the answer before asking for it",
        )
    else:
        answer_keys = stems(answer) - stems(topic.title)
        if answer_keys:
            shared = len(answer_keys & stems(prompt)) / len(answer_keys)
            if shared > quality.maximum_answer_leakage:
                fail(
                    ValidationCheck.ANSWER_LEAKAGE,
                    RejectionReason.ANSWER_LEAKAGE,
                    f"{shared:.0%} of the answer is already in the prompt",
                )
            else:
                record(ValidationCheck.ANSWER_LEAKAGE, CheckOutcome.PASS)
        else:
            record(ValidationCheck.ANSWER_LEAKAGE, CheckOutcome.PASS)

    # --- 9. topic alignment -------------------------------------------------------

    topic_keys = stems(topic.title)
    for concept in topic.important_concepts:
        topic_keys |= stems(concept)
    question_keys = stems(prompt) | stems(answer)
    # "What is 2 + 2?" never names its topic; demanding it would reject every one.
    inherited = bool(candidate.source_sentence) and bool(
        topic_keys & stems(candidate.source_sentence)
    )
    if not topic_keys:
        record(ValidationCheck.TOPIC_ALIGNMENT, CheckOutcome.SKIPPED, "no topic terms")
    elif topic_keys & question_keys:
        record(ValidationCheck.TOPIC_ALIGNMENT, CheckOutcome.PASS)
    elif inherited:
        record(
            ValidationCheck.TOPIC_ALIGNMENT,
            CheckOutcome.PASS,
            "aligned through the sentence it was read from",
        )
    else:
        fail(
            ValidationCheck.TOPIC_ALIGNMENT,
            RejectionReason.OFF_TOPIC,
            "the question does not test the topic it claims to",
        )

    # --- 10. explanation ----------------------------------------------------------

    if not candidate.explanation.strip():
        record(
            ValidationCheck.EXPLANATION,
            CheckOutcome.WARN,
            "no explanation to show after the answer",
        )
    elif supplementary:
        record(ValidationCheck.EXPLANATION, CheckOutcome.SKIPPED, "supplementary")
    elif cited_text and _support(candidate.explanation, cited_text) < (
        quality.minimum_explanation_support
    ):
        fail(
            ValidationCheck.EXPLANATION,
            RejectionReason.EXPLANATION_INCONSISTENT,
            "the explanation says things the cited source does not",
        )
    else:
        record(ValidationCheck.EXPLANATION, CheckOutcome.PASS)

    # --- 11. difficulty -----------------------------------------------------------

    if supportable_skills is not None and candidate.skill_type not in (
        supportable_skills
    ):
        # Degrading the claim is worse than refusing: the answer is not in the course.
        fail(
            ValidationCheck.DIFFICULTY,
            RejectionReason.DIFFICULTY_MISMATCH,
            f"the material does not support {candidate.skill_type.value} questions",
        )
    elif (
        candidate.difficulty is Difficulty.HARD
        and candidate.skill_type is SkillType.RECALL
    ):
        # Recall is not hard because the sentence is long.
        record(
            ValidationCheck.DIFFICULTY,
            CheckOutcome.WARN,
            "recall marked hard",
        )
    else:
        record(ValidationCheck.DIFFICULTY, CheckOutcome.PASS)

    # --- 12. duplication ----------------------------------------------------------

    duplicate_of: UUID | None = None
    similarity_score = 0.0
    if bank is not None:
        found = bank.find(candidate)
        if found is not None:
            duplicate_of, similarity_score = found
            fail(
                ValidationCheck.DUPLICATE,
                RejectionReason.DUPLICATE,
                f"equivalent to an existing question ({similarity_score:.0%})",
            )
        else:
            record(ValidationCheck.DUPLICATE, CheckOutcome.PASS)
    else:
        record(ValidationCheck.DUPLICATE, CheckOutcome.SKIPPED, "no bank supplied")

    # --- instruction-shaped content -----------------------------------------------

    # Text addressed to the system has no business in one, whatever put it there.
    if looks_like_instruction(prompt) or looks_like_instruction(answer):
        fail(
            ValidationCheck.COMPLETENESS,
            RejectionReason.INSTRUCTION_SHAPED_CONTENT,
            "the question contains text addressed to the system",
        )

    # --- conflict -----------------------------------------------------------------

    needs_review = False
    if has_conflict:
        # A key that picks one silently is false certainty; a person should decide.
        needs_review = True
        if RejectionReason.SOURCE_CONFLICT not in reasons:
            reasons.append(RejectionReason.SOURCE_CONFLICT)

    # --- verdict ------------------------------------------------------------------

    hard_failures = [
        reason for reason in reasons if reason is not RejectionReason.SOURCE_CONFLICT
    ]
    if hard_failures:
        status = ValidationStatus.INVALID
    elif needs_review:
        status = ValidationStatus.NEEDS_REVIEW
    else:
        status = ValidationStatus.VALID

    confidence = _confidence(checks, status)
    validation = QuestionValidation(
        status=status,
        checks=checks,
        reasons=reasons,
        quality_confidence=confidence,
        duplicate_of_uuid=duplicate_of,
        similarity=similarity_score,
    )

    if status is not ValidationStatus.VALID:
        logger.info(
            "assessments.candidate_rejected"
            if status is ValidationStatus.INVALID
            else "assessments.candidate_needs_review",
            question_type=candidate.question_type.value,
            reasons=[r.value for r in reasons],
        )
    return validation


def _confidence(
    checks: list[CheckResult], status: ValidationStatus
) -> QualityConfidence:
    """How much the gate trusts its own verdict."""
    if status is ValidationStatus.INVALID:
        return QualityConfidence.LOW
    warnings = sum(1 for check in checks if check.outcome is CheckOutcome.WARN)
    skipped = sum(1 for check in checks if check.outcome is CheckOutcome.SKIPPED)
    if status is ValidationStatus.NEEDS_REVIEW or warnings >= 2 or skipped >= 4:
        return QualityConfidence.LOW
    if warnings or skipped >= 2:
        return QualityConfidence.MEDIUM
    return QualityConfidence.HIGH


def citations_resolve(refs, active_chunk_uuids: set[UUID]):
    """Which of a question's citations still point at indexed material."""
    kept = [ref for ref in refs if ref.chunk_uuid in active_chunk_uuids]
    return kept, len(refs) - len(kept)
