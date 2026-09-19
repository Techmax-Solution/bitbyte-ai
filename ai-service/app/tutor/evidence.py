"""Evidence for a lesson."""

from __future__ import annotations

import uuid as uuid_module
from dataclasses import dataclass, field

import structlog
from sqlalchemy.orm import Session

from app.retrieval.evidence import (
    Answerability,
    EvidenceAssessment,
    ReasonCode,
    SupportStatus,
    query_terms,
    resolve,
)
from app.retrieval.search import SearchFilters, SearchResult, search
from app.tutor.schemas import (
    BlockedReason,
    ConfirmedTopicContext,
    InsufficientEvidenceOutcome,
    LessonCitation,
    RecoveryAction,
)

logger = structlog.get_logger(__name__)

# Enough for a short lesson without ranking material the caps will not use.
DEFAULT_TOP_K = 8

# More than this is a citation list, not a lesson; the rest discloses later.
MAX_STEP_CITATIONS = 3

# CONFLICTING is included: disagreement is teachable if shown, not resolved.
_TEACHABLE = frozenset(
    {
        SupportStatus.FULLY_SUPPORTED,
        SupportStatus.PARTIALLY_SUPPORTED,
        SupportStatus.CONFLICTING,
    }
)

_BLOCKED_REASONS: dict[ReasonCode, BlockedReason] = {
    ReasonCode.NO_RESULTS: BlockedReason.NO_MATERIAL,
    ReasonCode.TOPIC_ABSENT: BlockedReason.TOPIC_ABSENT,
    ReasonCode.MENTION_WITHOUT_EXPLANATION: BlockedReason.MENTION_ONLY,
    ReasonCode.IN_SCOPE_NOT_TAUGHT: BlockedReason.IN_SCOPE_NOT_TAUGHT,
    ReasonCode.UNRELIABLE_EXTRACTION: BlockedReason.UNRELIABLE_EXTRACTION,
    ReasonCode.SOURCES_DISAGREE: BlockedReason.SOURCES_DISAGREE,
}

# Ordered by what actually helps: a list of four options is one nobody reads.
_RECOVERY: dict[BlockedReason, tuple[RecoveryAction, ...]] = {
    BlockedReason.NO_MATERIAL: (
        RecoveryAction.ADD_MATERIAL,
        RecoveryAction.CHOOSE_ANOTHER_TOPIC,
    ),
    BlockedReason.TOPIC_ABSENT: (
        RecoveryAction.ADD_MATERIAL,
        RecoveryAction.CHOOSE_ANOTHER_TOPIC,
    ),
    BlockedReason.MENTION_ONLY: (
        RecoveryAction.ADD_MATERIAL,
        RecoveryAction.REVIEW_SOURCE,
    ),
    BlockedReason.IN_SCOPE_NOT_TAUGHT: (
        RecoveryAction.ADD_MATERIAL,
        RecoveryAction.REVIEW_SOURCE,
    ),
    BlockedReason.UNRELIABLE_EXTRACTION: (
        RecoveryAction.REVIEW_SOURCE,
        RecoveryAction.ADD_MATERIAL,
    ),
    BlockedReason.SOURCES_DISAGREE: (RecoveryAction.REVIEW_SOURCE,),
}


@dataclass
class TopicEvidence:
    """What the course can currently teach about one topic."""

    assessment: EvidenceAssessment
    results: list[SearchResult]
    query: str
    trace_id: str = ""
    retrieved_count: int = 0
    source_snapshot: str = ""
    warnings: list[str] = field(default_factory=list)
    # Left out of the lesson, correctly - and the student is still told, because
    # the coverage they get is thinner than the coverage they uploaded.
    skipped_low_confidence: list[SearchResult] = field(default_factory=list)

    @property
    def support_status(self) -> SupportStatus:
        return self.assessment.support_status

    @property
    def answerability(self) -> Answerability:
        return self.assessment.answerability

    @property
    def supporting(self) -> list[SearchResult]:
        return self.assessment.supporting

    @property
    def is_teachable(self) -> bool:
        """Whether a source-grounded lesson may be built at all."""
        return self.support_status in _TEACHABLE and bool(self.assessment.supporting)

    @property
    def has_conflict(self) -> bool:
        return bool(self.assessment.conflicting)

    @property
    def is_low_confidence(self) -> bool:
        """Whether a badly-read page is among the sources a claim rests on."""
        return any(r.is_low_confidence for r in self.assessment.supporting)

    @property
    def has_skipped_sources(self) -> bool:
        """Whether a relevant page was left out for being unreadable."""
        return bool(self.skipped_low_confidence)

    @property
    def confidence(self) -> float:
        """How confident generated content may be."""
        base = self.assessment.confidence
        if self.is_low_confidence:
            base = min(base, 0.5)
        if self.has_conflict:
            base = min(base, 0.4)
        if self.has_skipped_sources:
            base = min(base, 0.8)
        return round(base, 2)

    def citations(self, limit: int = MAX_STEP_CITATIONS) -> list[LessonCitation]:
        return [
            LessonCitation.from_search_result(r)
            for r in self.assessment.supporting[:limit]
        ]

    def conflict_citations(self) -> list[LessonCitation]:
        """Every source in the disagreement, never a chosen winner."""
        return [
            LessonCitation.from_search_result(r) for r in self.assessment.conflicting
        ]

    @property
    def source_quality(self) -> str:
        """The weakest reliability among the sources a claim rests on."""
        order = {"unusable": 0, "low": 1, "medium": 2, "high": 3}
        supporting = self.assessment.supporting
        if not supporting:
            return "unusable"
        return min(
            (r.reliability for r in supporting), key=lambda r: order.get(r, 3)
        )


def build_retrieval_query(topic: ConfirmedTopicContext) -> str:
    """The broad query, for recall."""
    parts = [topic.title]
    parts.extend(topic.important_concepts[:4])
    parts.extend(topic.learning_objectives[:1])
    return " ".join(p for p in parts if p).strip()


def build_resolver_query(topic_title: str) -> str:
    """The precise question, for judging sufficiency."""
    return f"Explain {topic_title}".strip()


def evidence_for(
    resolver_query: str,
    results: list[SearchResult],
    trace_id: str | None = None,
    source_snapshot: str = "",
) -> TopicEvidence:
    """Judge an already-retrieved result set."""
    assessment = resolve(resolver_query, results)

    # Found by which bad scans mention the query, so an unrelated one stays quiet.
    terms = query_terms(resolver_query)
    supporting_ids = {r.chunk_uuid for r in assessment.supporting}
    skipped = [
        r
        for r in results
        if r.is_low_confidence
        and r.chunk_uuid not in supporting_ids
        and any(term in r.text.lower() for term in terms)
    ]

    evidence = TopicEvidence(
        assessment=assessment,
        results=results,
        query=resolver_query,
        trace_id=trace_id or uuid_module.uuid4().hex,
        retrieved_count=len(results),
        source_snapshot=source_snapshot,
        skipped_low_confidence=skipped,
    )

    if evidence.has_conflict:
        evidence.warnings.append("sources_disagree")
    if evidence.is_low_confidence:
        evidence.warnings.append("low_confidence_sources")
    if evidence.has_skipped_sources:
        evidence.warnings.append("low_confidence_sources_skipped")

    logger.info(
        "tutor.evidence_resolved",
        trace_id=evidence.trace_id,
        support_status=assessment.support_status.value,
        answerability=assessment.answerability.value,
        reason_code=assessment.reason_code.value,
        retrieved=len(results),
        supporting=len(assessment.supporting),
    )
    return evidence


def gather_topic_evidence(
    session: Session,
    course_uuid,
    topic: ConfirmedTopicContext,
    top_k: int = DEFAULT_TOP_K,
    trace_id: str | None = None,
) -> TopicEvidence:
    """Retrieve and judge the material for one topic."""
    filters = SearchFilters(course_uuid=course_uuid)
    results = search(session, build_retrieval_query(topic), filters, top_k)
    return evidence_for(
        build_resolver_query(topic.title), results, trace_id=trace_id
    )


def gather_question_evidence(
    session: Session,
    course_uuid,
    question: str,
    top_k: int = DEFAULT_TOP_K,
    trace_id: str | None = None,
) -> TopicEvidence:
    """Retrieve and judge the material for a student's own question."""
    filters = SearchFilters(course_uuid=course_uuid)
    results = search(session, question, filters, top_k)
    return evidence_for(question, results, trace_id=trace_id)


def blocked_outcome(
    evidence: TopicEvidence,
    topic_title: str = "",
    allow_supplementary: bool = False,
) -> InsufficientEvidenceOutcome | None:
    """Why no lesson can be taught, or None when one can."""
    if evidence.is_teachable:
        return None

    assessment = evidence.assessment
    reason = _BLOCKED_REASONS.get(assessment.reason_code, BlockedReason.NO_MATERIAL)
    actions = list(_RECOVERY.get(reason, (RecoveryAction.ADD_MATERIAL,)))

    # Unprompted, it turns "we cannot teach this" into an advert for guessing.
    if allow_supplementary and RecoveryAction.USE_SUPPLEMENTARY not in actions:
        actions.append(RecoveryAction.USE_SUPPLEMENTARY)

    message = assessment.explanation
    if topic_title and reason is BlockedReason.TOPIC_ABSENT:
        message = (
            f"Your uploaded course materials do not currently contain enough "
            f"information to teach {topic_title} from this course."
        )
    elif topic_title and reason is BlockedReason.IN_SCOPE_NOT_TAUGHT:
        message = (
            f"{topic_title} is listed in your course scope, but the uploaded "
            f"materials do not currently contain enough instructional content "
            f"to teach it reliably."
        )
    elif topic_title and reason is BlockedReason.MENTION_ONLY:
        message = (
            f"{topic_title} appears in your uploaded material, but the source "
            f"does not explain it in enough detail to teach from."
        )
    elif reason is BlockedReason.UNRELIABLE_EXTRACTION:
        message = (
            "Material related to this topic was found, but the relevant pages "
            "were not extracted clearly enough to rely on."
        )

    return InsufficientEvidenceOutcome(
        reason=reason,
        support_status=assessment.support_status.value,
        reason_code=assessment.reason_code.value,
        message=message,
        missing_evidence=list(assessment.missing_aspects),
        available_actions=actions,
        citations=evidence.citations(),
        conflict_citations=evidence.conflict_citations(),
    )


def supported_terms(results: list[SearchResult]) -> set[str]:
    """Every topical term the sources actually contain."""
    terms: set[str] = set()
    for result in results:
        terms.update(query_terms(result.text))
    return terms
