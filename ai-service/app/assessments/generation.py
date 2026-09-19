"""The quiz generation pipeline.

Confirmed topics in, a validated quiz out, or an honest account of why not.

The order is the point:

    confirmed topic -> coverage -> retrieval -> evidence resolver -> blueprint
    -> candidates -> eleven validators -> deduplication -> composition -> quiz

The evidence resolver runs *before* anything is generated, which is what makes
the central rule hold by construction: a topic the material cannot assess never
reaches the generator, so there is nothing to check afterwards and no chance
for a model's general knowledge of the subject to fill the gap.

**The blueprint is a request, not a demand.** A topic quiz asks for two recall,
three understanding, two application and one transfer question. Where the
material supports one sentence, it supports recall and nothing beyond it, and
the honest answer is fewer questions plus a statement of what could not be
built. Three hallucinated hard-application questions are worse than three
missing ones, and only one of those two outcomes is fixed by uploading a
lecture.

So a shortfall is a first-class part of the result rather than an error. "You
asked for ten and the material supports six, and the four missing are hard
application items" is a useful thing to be able to say - to the student, and to
whoever has to decide what to upload.

Reuse comes before generation. A validated question whose sources are still
active and whose topic is still confirmed is used again rather than rebuilt,
which is what stops every quiz costing a full generation run.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from uuid import UUID

import structlog
from sqlalchemy.orm import Session

from app.assessments.candidates import (
    build_candidates,
    supportable_skills,
)
from app.assessments.policy import AssessmentPolicy, get_policy
from app.assessments.schemas import (
    AssessmentType,
    BlueprintSlot,
    Difficulty,
    GenerationStatus,
    QualityConfidence,
    Question,
    QuestionCandidate,
    QuestionType,
    QuestionValidity,
    Quiz,
    QuizBlueprint,
    QuizGenerationRequest,
    QuizGenerationResult,
    RejectedCandidate,
    SkillType,
    TopicRef,
    UnfulfilledRequirement,
    ValidationStatus,
)
from app.assessments.validation import QuestionBank, validate
from app.retrieval.evidence import ReasonCode, SupportStatus
from app.tutor.evidence import TopicEvidence, gather_topic_evidence
from app.tutor.schemas import ConfirmedTopicContext

logger = structlog.get_logger(__name__)


# How a blocked evidence verdict becomes a generation status. Each names a
# different gap and a different thing for the student to do about it.
_BLOCKED: dict[ReasonCode, GenerationStatus] = {
    ReasonCode.NO_RESULTS: GenerationStatus.MISSING_SOURCE_COVERAGE,
    ReasonCode.TOPIC_ABSENT: GenerationStatus.MISSING_SOURCE_COVERAGE,
    ReasonCode.MENTION_WITHOUT_EXPLANATION: (
        GenerationStatus.INSUFFICIENT_ASSESSMENT_EVIDENCE
    ),
    ReasonCode.IN_SCOPE_NOT_TAUGHT: GenerationStatus.MISSING_SOURCE_COVERAGE,
    ReasonCode.UNRELIABLE_EXTRACTION: GenerationStatus.BLOCKED_LOW_CONFIDENCE,
}

# Which questions are worth most when the count has to be cut. Application and
# transfer items are what separate a quiz from a vocabulary test, so truncation
# must not be by arrival order.
_SKILL_VALUE: dict[SkillType, int] = {
    SkillType.TRANSFER: 6,
    SkillType.APPLICATION: 5,
    SkillType.ANALYSIS: 4,
    SkillType.PROCEDURAL: 4,
    SkillType.UNDERSTANDING: 3,
    SkillType.RECALL: 1,
}


def default_blueprint(
    assessment_type: AssessmentType,
    topics: list[TopicRef],
    policy: AssessmentPolicy | None = None,
) -> QuizBlueprint:
    """The composition a quiz of this kind should have.

    Built from the policy's skill mix rather than a flat count, because "eight
    questions" says nothing about whether the quiz measures anything. A topic
    quiz of eight recall items and one of eight mixed items are different
    instruments with the same length.
    """
    active = policy or get_policy()
    limits = active.blueprint
    count = limits.count_for(assessment_type)
    mix = limits.skill_mix.get(assessment_type.value, {})

    slots: list[BlueprintSlot] = []
    assigned = 0
    for skill_value, share in mix.items():
        slot_count = int(round(count * share))
        if slot_count <= 0:
            continue
        slots.append(
            BlueprintSlot(count=slot_count, skill_type=SkillType(skill_value))
        )
        assigned += slot_count

    # Rounding leaves a remainder often enough to handle deliberately.
    if assigned < count and slots:
        slots[0] = slots[0].model_copy(
            update={"count": slots[0].count + (count - assigned)}
        )

    return QuizBlueprint(
        assessment_type=assessment_type,
        question_count=count,
        slots=slots,
        topic_uuids=[topic.topic_uuid for topic in topics],
    )


def _blocked_result(
    request: QuizGenerationRequest,
    topic: TopicRef,
    evidence: TopicEvidence,
    requested: int,
) -> QuizGenerationResult:
    """Why no quiz could be built, in the student's terms."""
    assessment = evidence.assessment
    status = _BLOCKED.get(
        assessment.reason_code, GenerationStatus.INSUFFICIENT_ASSESSMENT_EVIDENCE
    )

    if assessment.reason_code is ReasonCode.IN_SCOPE_NOT_TAUGHT:
        message = (
            f"{topic.title} is listed in your course scope, but the uploaded "
            f"materials do not contain enough to set questions on it."
        )
    elif assessment.reason_code is ReasonCode.MENTION_WITHOUT_EXPLANATION:
        message = (
            f"{topic.title} appears in your uploaded material, but the source "
            f"does not explain it in enough detail to set questions from."
        )
    elif assessment.reason_code is ReasonCode.UNRELIABLE_EXTRACTION:
        message = (
            f"Material about {topic.title} was found, but the relevant pages "
            f"were not extracted clearly enough to key answers from."
        )
    else:
        message = (
            f"Your uploaded course materials do not contain enough information "
            f"about {topic.title} to set questions on it."
        )

    logger.info(
        "assessments.generation_blocked",
        topic=topic.title,
        status=status.value,
        reason_code=assessment.reason_code.value,
        support_status=assessment.support_status.value,
    )
    return QuizGenerationResult(
        status=status,
        requested_count=requested,
        message=message,
        reason_code=assessment.reason_code.value,
        retrieval_trace_id=evidence.trace_id,
        warnings=list(evidence.warnings),
    )


def _to_question(
    candidate: QuestionCandidate,
    validation,
    request: QuizGenerationRequest,
    topic: TopicRef,
    evidence: TopicEvidence,
) -> Question:
    now = datetime.now(UTC)
    return Question(
        course_uuid=request.course_uuid,
        topic_uuid=topic.topic_uuid,
        topic_title=topic.title,
        assessment_type=request.assessment_type,
        question_type=candidate.question_type,
        prompt=candidate.prompt,
        options=list(candidate.options),
        expected_answer=candidate.expected_answer,
        rubric=candidate.rubric,
        explanation=candidate.explanation,
        difficulty=candidate.difficulty,
        skill_type=candidate.skill_type,
        max_score=candidate.max_score,
        provenance_type=candidate.provenance_type,
        source_refs=list(candidate.source_refs),
        source_sentence=candidate.source_sentence,
        fingerprint=candidate.fingerprint,
        # A question the gate flagged is stored as needing review, never
        # silently published and never silently discarded. Only VALIDATED
        # reaches a student.
        validity_status=(
            QuestionValidity.VALIDATED
            if validation.status is ValidationStatus.VALID
            else QuestionValidity.NEEDS_REVIEW
        ),
        quality_confidence=validation.quality_confidence,
        course_map_version=request.course_map_version,
        source_snapshot=_snapshot(evidence),
        created_at=now,
        updated_at=now,
    )


def _snapshot(evidence: TopicEvidence) -> str:
    """A fingerprint of the material a question was built on.

    Derived from the chunks used, so a re-extraction that changes the text
    produces a different snapshot and a re-upload that changes nothing does
    not.
    """
    digest = hashlib.sha256()
    for result in sorted(evidence.supporting, key=lambda r: str(r.chunk_uuid)):
        digest.update(result.text.encode())
    return digest.hexdigest()[:16]


def _compose(
    pool: list[Question],
    blueprint: QuizBlueprint,
    policy: AssessmentPolicy,
) -> tuple[list[Question], list[UnfulfilledRequirement]]:
    """Fill the blueprint from what was actually validated.

    Slots are filled in order and what cannot be filled is reported. The
    leftover capacity is then topped up by value, so a quiz short of its
    transfer question does not also come back short of its total.
    """
    remaining = list(pool)
    chosen: list[Question] = []
    unfulfilled: list[UnfulfilledRequirement] = []

    for slot in blueprint.slots:
        matches = [q for q in remaining if slot.matches(q)]
        taken = matches[: slot.count]
        for question in taken:
            remaining.remove(question)
        chosen.extend(taken)

        if len(taken) < slot.count:
            unfulfilled.append(
                UnfulfilledRequirement(
                    requested=slot.count,
                    delivered=len(taken),
                    skill_type=slot.skill_type,
                    difficulty=slot.difficulty,
                    question_type=slot.question_type,
                    reason=(
                        "the uploaded material does not support questions of "
                        "this kind for this topic"
                    ),
                )
            )

    # Top up to the requested length with the most valuable of what is left,
    # rather than leaving a quiz short for the sake of a mix nobody asked to be
    # strict about.
    shortfall = blueprint.question_count - len(chosen)
    if shortfall > 0 and remaining:
        remaining.sort(key=lambda q: -_SKILL_VALUE.get(q.skill_type, 1))
        chosen.extend(remaining[:shortfall])

    chosen.sort(key=lambda q: (_SKILL_VALUE.get(q.skill_type, 1), q.prompt))
    return chosen[: blueprint.question_count], unfulfilled


def _reusable(
    request: QuizGenerationRequest, topic: TopicRef, evidence: TopicEvidence
) -> list[Question]:
    """Stored questions that may be used again.

    Four conditions, all necessary. The source snapshot is the one people
    forget: a question validated against material that has since been
    re-extracted is a question whose answer key nobody has re-checked.
    """
    snapshot = _snapshot(evidence)
    recent = set(request.recent_question_fingerprints)
    usable: list[Question] = []

    for question in request.existing_questions:
        if question.topic_uuid != topic.topic_uuid:
            continue
        if not question.is_deliverable:
            continue
        if question.course_map_version != request.course_map_version:
            continue
        if question.source_snapshot and question.source_snapshot != snapshot:
            continue
        if question.fingerprint and question.fingerprint in recent:
            # Asked recently. Reusing it tests whether they remember the
            # question rather than the material.
            continue
        usable.append(question)
    return usable


def generate_for_topics(
    request: QuizGenerationRequest,
    evidence_by_topic: dict[UUID, TopicEvidence],
    policy: AssessmentPolicy | None = None,
) -> QuizGenerationResult:
    """Build a quiz from evidence already gathered for each topic.

    Separated from retrieval so the pipeline can be tested against known
    material without a database, which is how nearly all of it is tested.
    """
    active = policy or get_policy()
    blueprint = request.blueprint or default_blueprint(
        request.assessment_type, request.topics, active
    )
    requested = blueprint.question_count

    live_topics = [topic for topic in request.topics if not topic.excluded]
    if not live_topics:
        return QuizGenerationResult(
            status=GenerationStatus.INVALID_TOPIC,
            requested_count=requested,
            message=(
                "Every topic requested has been excluded from the confirmed "
                "course map, so no quiz was generated for it."
            ),
            reason_code="topic_excluded",
        )

    pool: list[Question] = []
    rejected: list[RejectedCandidate] = []
    candidates_seen = 0
    reused = 0
    warnings: list[str] = []
    trace_ids: list[str] = []
    blocked_single: QuizGenerationResult | None = None

    bank = QuestionBank(active)
    for question in request.existing_questions:
        bank.add_question(question)

    for topic in live_topics:
        evidence = evidence_by_topic.get(topic.topic_uuid)
        if evidence is None:
            continue
        trace_ids.append(evidence.trace_id)
        warnings.extend(evidence.warnings)

        if not evidence.is_teachable:
            if len(live_topics) == 1:
                blocked_single = _blocked_result(request, topic, evidence, requested)
            continue

        carried = _reusable(request, topic, evidence)
        pool.extend(carried)
        reused += len(carried)

        has_conflict = evidence.support_status is SupportStatus.CONFLICTING
        skills = supportable_skills(evidence, topic, active)
        source_texts = {r.chunk_uuid: r.text for r in evidence.supporting}
        reliability = {r.chunk_uuid: r.reliability for r in evidence.supporting}

        for candidate in build_candidates(evidence, topic, active):
            candidates_seen += 1
            validation = validate(
                candidate,
                topic,
                source_texts,
                reliability=reliability,
                bank=bank,
                has_conflict=has_conflict,
                supportable_skills=skills,
                policy=active,
            )
            if not validation.is_publishable:
                rejected.append(
                    RejectedCandidate(
                        prompt=candidate.prompt,
                        question_type=candidate.question_type,
                        difficulty=candidate.difficulty,
                        skill_type=candidate.skill_type,
                        reasons=validation.reasons,
                        failed_checks=[
                            c.check
                            for c in validation.checks
                            if c.outcome.value == "fail"
                        ],
                    )
                )
                continue

            bank.add_candidate(candidate)
            pool.append(
                _to_question(candidate, validation, request, topic, evidence)
            )

    if blocked_single is not None and not pool:
        blocked_single.rejected = rejected
        blocked_single.candidates_considered = candidates_seen
        return blocked_single

    # Only validated questions reach a student. Ones needing review are kept in
    # the result for a human but never composed into the quiz.
    deliverable = [q for q in pool if q.is_deliverable]
    if not deliverable:
        return QuizGenerationResult(
            status=GenerationStatus.NO_VALID_QUESTIONS,
            requested_count=requested,
            rejected=rejected,
            candidates_considered=candidates_seen,
            message=(
                "Questions could be drafted from this material, but none of "
                "them passed the quality checks."
            ),
            retrieval_trace_id=trace_ids[0] if trace_ids else "",
            warnings=sorted(set(warnings)),
        )

    chosen, unfulfilled = _compose(deliverable, blueprint, active)
    quiz = Quiz(
        course_uuid=request.course_uuid,
        student_uuid=request.student_uuid,
        assessment_type=request.assessment_type,
        questions=chosen,
        blueprint=blueprint,
        feedback_policy=request.feedback_policy,
        time_limit_seconds=request.time_limit_seconds,
        topic_uuids=[t.topic_uuid for t in live_topics],
        mission_activity_uuid=request.mission_activity_uuid,
        course_map_version=request.course_map_version,
        source_snapshot=(
            _snapshot(next(iter(evidence_by_topic.values())))
            if evidence_by_topic
            else ""
        ),
        generated_at=datetime.now(UTC),
    )

    status = (
        GenerationStatus.GENERATED
        if not unfulfilled and len(chosen) >= requested
        else GenerationStatus.PARTIAL
    )

    logger.info(
        "assessments.quiz_generated",
        assessment_type=request.assessment_type.value,
        topics=len(live_topics),
        requested=requested,
        delivered=len(chosen),
        reused=reused,
        candidates=candidates_seen,
        rejected=len(rejected),
        unfulfilled=len(unfulfilled),
        status=status.value,
    )
    return QuizGenerationResult(
        status=status,
        quiz=quiz,
        rejected=rejected,
        unfulfilled=unfulfilled,
        requested_count=requested,
        generated_valid_count=len(chosen),
        candidates_considered=candidates_seen,
        reused_count=reused,
        message=(
            ""
            if status is GenerationStatus.GENERATED
            else (
                f"{len(chosen)} of {requested} questions could be set from the "
                f"material available."
            )
        ),
        retrieval_trace_id=trace_ids[0] if trace_ids else "",
        warnings=sorted(set(warnings)),
    )


def generate_from_db(
    session: Session,
    request: QuizGenerationRequest,
    policy: AssessmentPolicy | None = None,
) -> QuizGenerationResult:
    """Retrieve each topic's evidence and build the quiz, in one call.

    Retrieval goes through Phase 2 with the course applied in SQL, so material
    from another course cannot reach a question.
    """
    evidence_by_topic: dict[UUID, TopicEvidence] = {}
    for topic in request.topics:
        if topic.excluded:
            continue
        context = ConfirmedTopicContext(
            topic_uuid=topic.topic_uuid,
            title=topic.title,
            course_map_version=request.course_map_version,
            coverage_status=topic.coverage_status,
            scope_status=topic.scope_status,
            important_concepts=topic.important_concepts,
            learning_objectives=topic.learning_objectives,
        )
        evidence_by_topic[topic.topic_uuid] = gather_topic_evidence(
            session, request.course_uuid, context
        )
    return generate_for_topics(request, evidence_by_topic, policy)


def difficulty_distribution(quiz: Quiz) -> dict[str, int]:
    counts: dict[str, int] = {}
    for question in quiz.questions:
        counts[question.difficulty.value] = counts.get(question.difficulty.value, 0) + 1
    return counts


def skill_distribution(quiz: Quiz) -> dict[str, int]:
    counts: dict[str, int] = {}
    for question in quiz.questions:
        counts[question.skill_type.value] = counts.get(question.skill_type.value, 0) + 1
    return counts


def topic_share(quiz: Quiz) -> dict[str, int]:
    counts: dict[str, int] = {}
    for question in quiz.questions:
        key = question.topic_title or str(question.topic_uuid)
        counts[key] = counts.get(key, 0) + 1
    return counts


__all__ = [
    "Difficulty",
    "QuestionType",
    "QualityConfidence",
    "default_blueprint",
    "difficulty_distribution",
    "generate_for_topics",
    "generate_from_db",
    "skill_distribution",
    "topic_share",
]
