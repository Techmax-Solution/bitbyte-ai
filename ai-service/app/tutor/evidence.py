"""Evidence for a lesson.

The gate between "a topic was planned" and "a lesson may be taught".

Nothing here re-implements retrieval or evidence resolution. Phase 2 already
decides whether uploaded material can support a claim, and it decides it from
measurable properties of the text rather than from a model's impression, which
is what makes the answer stable and free. This module asks that question on the
tutor's behalf and translates the verdict into what the session should do.

The translation is where the product lives. The resolver distinguishes six
support states; a tutor that collapsed them into "enough" and "not enough"
would lose the three distinctions the whole product rests on:

- **absent** - the course does not cover this. Say so.
- **in scope, not taught** - the syllabus lists it and no material teaches it.
  A different sentence, because the student's next action is different: they
  are missing a file, not studying the wrong course.
- **mention only** - the words appear on a slide and nothing explains them.
  Generating a confident lesson from a bullet point is the failure mode this
  product exists to prevent.

Two queries are used and they are not the same query. Retrieval is asked
broadly, with the topic's concepts included, because recall costs nothing here.
The resolver is asked precisely - "Explain X" - because it judges whether the
request can be answered, and padding that request with adjacent vocabulary
would dilute the term coverage it measures and turn a genuine gap into an
apparent partial answer.
"""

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

# Enough context for a short lesson without paying to rank material the step
# caps will never let it use.
DEFAULT_TOP_K = 8

# Sources shown with any one step. More than this is a citation list, not a
# lesson, and the frontend discloses the rest progressively.
MAX_STEP_CITATIONS = 3

# Support states a lesson may be built on. CONFLICTING is included
# deliberately: disagreement between a lecturer's slide and a student's note is
# teachable material, provided the disagreement is shown rather than resolved.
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

# What the student can do about each kind of gap. Ordered by how likely it is
# to actually help, because a list of four options is a list nobody reads.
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
    """What the course can currently teach about one topic.

    Carries the retrieval results alongside the verdict so no part of the tutor
    has to search again, and so a citation can only ever name a chunk that was
    actually judged.
    """

    assessment: EvidenceAssessment
    results: list[SearchResult]
    query: str
    trace_id: str = ""
    retrieved_count: int = 0
    source_snapshot: str = ""
    warnings: list[str] = field(default_factory=list)
    # Pages about this topic that were read too badly to teach from, and so are
    # not in `supporting`. The lesson is built without them, which is correct -
    # and the student should still be told a page was left out, because the
    # coverage they are getting is thinner than the coverage they uploaded.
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
        """Whether a badly-read page is among the sources a claim rests on.

        Reachable when sources disagree, because a conflict is reported with
        every source in it rather than with the unreliable ones quietly
        dropped: a student cannot judge a disagreement they are only shown half
        of.
        """
        return any(r.is_low_confidence for r in self.assessment.supporting)

    @property
    def has_skipped_sources(self) -> bool:
        """Whether a relevant page was left out for being unreadable."""
        return bool(self.skipped_low_confidence)

    @property
    def confidence(self) -> float:
        """How confident generated content may be.

        Capped rather than reported, because the number becomes a claim the
        student sees. A lesson built partly on text the extractor was unsure
        of, or on sources that disagree, must not present itself as settled -
        and one built while a relevant page was skipped is working from less
        than the student uploaded.
        """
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
        """The weakest reliability among the sources a claim rests on.

        The weakest rather than the mean: an explanation is only as defensible
        as the worst page it draws on, and averaging hides exactly the page
        somebody will complain about.
        """
        order = {"unusable": 0, "low": 1, "medium": 2, "high": 3}
        supporting = self.assessment.supporting
        if not supporting:
            return "unusable"
        return min(
            (r.reliability for r in supporting), key=lambda r: order.get(r, 3)
        )


def build_retrieval_query(topic: ConfirmedTopicContext) -> str:
    """The broad query, for recall.

    Concepts from the confirmed map are included because they are the
    lecturer's own vocabulary for the topic and often match the material's
    wording better than the topic title does.
    """
    parts = [topic.title]
    parts.extend(topic.important_concepts[:4])
    parts.extend(topic.learning_objectives[:1])
    return " ".join(p for p in parts if p).strip()


def build_resolver_query(topic_title: str) -> str:
    """The precise question, for judging sufficiency.

    Phrased as a request to teach, which is what a lesson is. The resolver
    treats instructional intent as needing explanatory evidence rather than a
    passing reference, and that distinction is the whole reason a slide reading
    "Week 3: Multiplication" does not become a lesson.
    """
    return f"Explain {topic_title}".strip()


def evidence_for(
    resolver_query: str,
    results: list[SearchResult],
    trace_id: str | None = None,
    source_snapshot: str = "",
) -> TopicEvidence:
    """Judge an already-retrieved result set.

    Separated from retrieval so the pedagogy can be tested against known
    evidence without a database, and so a caller holding results from another
    purpose does not have to search twice.
    """
    assessment = resolve(resolver_query, results)

    # Pages the resolver dropped for being unreadable. Found by asking which
    # low-confidence results mention the query at all, so an unrelated bad scan
    # elsewhere in the course does not put a caveat on every lesson.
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
    """Retrieve and judge the material for one topic.

    Course scope is applied in SQL by the Phase 2 filters, so material from
    another course cannot reach the ranking stage, let alone a lesson.
    """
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
    """Retrieve and judge the material for a student's own question.

    The question is used verbatim for both retrieval and resolution. Rewriting
    it into a "better" query would change what counts as supporting evidence
    for a question the student did not ask.
    """
    filters = SearchFilters(course_uuid=course_uuid)
    results = search(session, question, filters, top_k)
    return evidence_for(question, results, trace_id=trace_id)


def blocked_outcome(
    evidence: TopicEvidence,
    topic_title: str = "",
    allow_supplementary: bool = False,
) -> InsufficientEvidenceOutcome | None:
    """Why no lesson can be taught, or None when one can.

    The message is the resolver's own explanation rather than a rewrite of it,
    so the wording a student sees stays consistent with what Phase 2 decided
    and does not drift into a softer claim.
    """
    if evidence.is_teachable:
        return None

    assessment = evidence.assessment
    reason = _BLOCKED_REASONS.get(assessment.reason_code, BlockedReason.NO_MATERIAL)
    actions = list(_RECOVERY.get(reason, (RecoveryAction.ADD_MATERIAL,)))

    # Offered only where the student has already opted in. Suggesting it
    # unprompted turns "we cannot teach this from your course" into an advert
    # for guessing, which is the wrong lesson to teach about evidence.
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
    """Every topical term the sources actually contain.

    Used to check that a generated practice example stays inside the concepts
    the course teaches. An example about fractions, produced from a source that
    only covers whole-number multiplication, introduces a concept the student
    has no grounding in and no way to check.
    """
    terms: set[str] = set()
    for result in results:
        terms.update(query_terms(result.text))
    return terms
