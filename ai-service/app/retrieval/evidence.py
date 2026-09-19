"""Evidence resolver."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

import structlog

from app.retrieval.search import SearchResult

logger = structlog.get_logger(__name__)

# Fewer words than this is a heading or an agenda line, not an explanation.
MIN_EXPLANATORY_WORDS = 25

# Below this, the material does not address the question at all.
MIN_TERM_COVERAGE = 0.4

# Below this, the topic is mentioned but not developed.
MIN_SUPPORT_COVERAGE = 0.7

# Kept short: an aggressive stop list discards terms technical material needs.
_STOPWORDS = frozenset(
    """a an and are as at be by can could do does explain for from how i in is it
    its me my of on or please show that the their them then there these this to
    up us was what when where which who why will with would you your""".split()
)

# Teaching needs explanatory evidence, so a mention is insufficient.
_INSTRUCTIONAL_INTENT = re.compile(
    r"\b(explain|teach|how (do|does|to)|walk me through|show me how|"
    r"demonstrate|derive|prove|why does|describe how)\b",
    re.IGNORECASE,
)

# Requests about scope rather than content: whether something is on the course.
_SCOPE_INTENT = re.compile(
    r"\b(is|are|does|do)\b.{0,40}\b(part of|covered|included|in (this|the) course|"
    r"on the syllabus|examinable)\b",
    re.IGNORECASE,
)


class SupportStatus(str, Enum):
    """How well the sources support the request."""

    FULLY_SUPPORTED = "fully_supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    MENTION_ONLY = "mention_only"
    UNSUPPORTED = "unsupported"
    CONFLICTING = "conflicting"
    LOW_CONFIDENCE = "low_confidence"


class Answerability(str, Enum):
    """Whether an answer should be attempted at all."""

    SUFFICIENT = "sufficient"
    PARTIAL = "partial"
    INSUFFICIENT = "insufficient"


class ReasonCode(str, Enum):
    """Why the resolver decided as it did."""

    NO_RESULTS = "no_results"
    TOPIC_ABSENT = "topic_absent"
    MENTION_WITHOUT_EXPLANATION = "mention_without_explanation"
    PARTIAL_COVERAGE = "partial_coverage"
    SOURCES_DISAGREE = "sources_disagree"
    UNRELIABLE_EXTRACTION = "unreliable_extraction"
    SUFFICIENT_EVIDENCE = "sufficient_evidence"
    IN_SCOPE_NOT_TAUGHT = "in_scope_not_taught"


@dataclass
class EvidenceAssessment:
    """The resolver's structured verdict."""

    support_status: SupportStatus
    answerability: Answerability
    reason_code: ReasonCode
    confidence: float

    supporting: list[SearchResult] = field(default_factory=list)
    conflicting: list[SearchResult] = field(default_factory=list)
    supported_aspects: list[str] = field(default_factory=list)
    missing_aspects: list[str] = field(default_factory=list)
    explanation: str = ""

    @property
    def can_answer(self) -> bool:
        return self.answerability in {Answerability.SUFFICIENT, Answerability.PARTIAL}

    @property
    def is_low_confidence(self) -> bool:
        return self.support_status is SupportStatus.LOW_CONFIDENCE


def query_terms(query: str) -> list[str]:
    """Topical terms from a question, stopwords removed."""
    tokens = re.findall(r"[a-z0-9_+\-*/=<>^]+", query.lower())
    terms = []
    for token in tokens:
        if token in _STOPWORDS:
            continue
        # Keep any token carrying a digit or an operator, however short.
        if len(token) > 2 or any(c.isdigit() for c in token) or not token.isalpha():
            terms.append(token)
    return terms


def _coverage(terms: list[str], text: str) -> tuple[float, list[str], list[str]]:
    """Share of query terms present in the text, and which are missing."""
    if not terms:
        return 0.0, [], []

    lowered = text.lower()
    found = [t for t in terms if t in lowered]
    missing = [t for t in terms if t not in lowered]
    return len(found) / len(terms), found, missing


def _explanatory_words(results: list[SearchResult], terms: list[str]) -> int:
    """Words in chunks that actually discuss the query terms."""
    total = 0
    for result in results:
        lowered = result.text.lower()
        if any(term in lowered for term in terms):
            total += result.word_count or len(result.text.split())
    return total


_NUMERIC_CLAIM = re.compile(r"(\d+\s*[+\-*/x×]\s*\d+)\s*=\s*(\d+)")


def _detect_conflicts(results: list[SearchResult]) -> list[SearchResult]:
    """Sources that state contradictory results for the same expression."""
    claims: dict[str, list[tuple[str, SearchResult]]] = {}

    for result in results:
        for expression, value in _NUMERIC_CLAIM.findall(result.text):
            key = re.sub(r"\s+", "", expression.lower())
            claims.setdefault(key, []).append((value, result))

    conflicting: list[SearchResult] = []
    for entries in claims.values():
        values = {value for value, _ in entries}
        if len(values) > 1:
            conflicting.extend(result for _, result in entries)

    # Preserve order and remove duplicates without losing any source.
    seen = set()
    unique = []
    for result in conflicting:
        if result.chunk_uuid not in seen:
            seen.add(result.chunk_uuid)
            unique.append(result)
    return unique


def _is_scope_evidence(result: SearchResult) -> bool:
    """Whether a chunk is a syllabus or outline listing rather than teaching."""
    if result.material_type == "course_outline":
        return True
    path = (result.heading_path or "").lower()
    return any(
        marker in path for marker in ("outline", "syllabus", "contents", "schedule")
    )


def resolve(
    query: str,
    results: list[SearchResult],
    assessment_threshold: float = 0.75,
) -> EvidenceAssessment:
    """Judge whether the retrieved sources can support an answer."""
    terms = query_terms(query)

    if not results:
        return EvidenceAssessment(
            support_status=SupportStatus.UNSUPPORTED,
            answerability=Answerability.INSUFFICIENT,
            reason_code=ReasonCode.NO_RESULTS,
            confidence=0.0,
            missing_aspects=terms,
            explanation=(
                "The uploaded course materials do not contain content matching "
                "this question."
            ),
        )

    combined = " ".join(result.text for result in results)
    coverage, found, missing = _coverage(terms, combined)

    # Checked first so phrasing like "from my materials" cannot mask scope evidence.
    scope_sources = [r for r in results if _is_scope_evidence(r)]
    topic_in_scope = any(
        any(term in r.text.lower() for term in terms if len(term) > 3)
        for r in scope_sources
    )
    if topic_in_scope and _SCOPE_INTENT.search(query):
        # Right evidence for scope, even though it could not teach the topic.
        return EvidenceAssessment(
            support_status=SupportStatus.FULLY_SUPPORTED,
            answerability=Answerability.SUFFICIENT,
            reason_code=ReasonCode.SUFFICIENT_EVIDENCE,
            confidence=0.8,
            supporting=scope_sources,
            supported_aspects=found,
            explanation=(
                "Your course outline lists this topic, so it is within the "
                "scope of the course."
            ),
        )

    if topic_in_scope and _INSTRUCTIONAL_INTENT.search(query):
        return EvidenceAssessment(
            support_status=SupportStatus.MENTION_ONLY,
            answerability=Answerability.INSUFFICIENT,
            reason_code=ReasonCode.IN_SCOPE_NOT_TAUGHT,
            confidence=0.3,
            supporting=scope_sources,
            supported_aspects=found,
            missing_aspects=["explanatory material"],
            explanation=(
                "This topic is listed in your course outline, but the uploaded "
                "materials do not yet include teaching content for it."
            ),
        )

    # Retrieval always returns neighbours, so this is the common uncovered case.
    if coverage < MIN_TERM_COVERAGE:
        return EvidenceAssessment(
            support_status=SupportStatus.UNSUPPORTED,
            answerability=Answerability.INSUFFICIENT,
            reason_code=ReasonCode.TOPIC_ABSENT,
            confidence=0.0,
            missing_aspects=missing,
            explanation=(
                "The uploaded course materials do not contain enough information "
                "about this topic."
            ),
        )

    conflicting = _detect_conflicts(results)
    if conflicting:
        return EvidenceAssessment(
            support_status=SupportStatus.CONFLICTING,
            answerability=Answerability.PARTIAL,
            reason_code=ReasonCode.SOURCES_DISAGREE,
            confidence=0.4,
            supporting=results,
            conflicting=conflicting,
            supported_aspects=found,
            explanation=(
                "The uploaded sources disagree on this point. Both are shown "
                "rather than choosing between them."
            ),
        )

    relevant = [r for r in results if any(t in r.text.lower() for t in terms)]
    usable = [r for r in relevant if not r.is_low_confidence]

    # An answer built on it would present OCR guesswork as course content.
    if relevant and not usable:
        return EvidenceAssessment(
            support_status=SupportStatus.LOW_CONFIDENCE,
            answerability=Answerability.INSUFFICIENT,
            reason_code=ReasonCode.UNRELIABLE_EXTRACTION,
            confidence=0.2,
            supporting=relevant,
            supported_aspects=found,
            explanation=(
                "Material related to this topic was found, but the relevant "
                "pages were not extracted reliably enough to answer from."
            ),
        )

    explanatory = _explanatory_words(usable, terms)
    wants_teaching = bool(_INSTRUCTIONAL_INTENT.search(query))
    asks_about_scope = bool(_SCOPE_INTENT.search(query))
    scope_only = usable and all(_is_scope_evidence(r) for r in usable)

    # A syllabus can confirm that a topic is on the course, but cannot teach it.
    if scope_only and not asks_about_scope:
        return EvidenceAssessment(
            support_status=SupportStatus.MENTION_ONLY,
            answerability=Answerability.INSUFFICIENT,
            reason_code=ReasonCode.IN_SCOPE_NOT_TAUGHT,
            confidence=0.3,
            supporting=usable,
            supported_aspects=found,
            missing_aspects=["explanatory material"],
            explanation=(
                "This topic is listed in your course outline, but the uploaded "
                "materials do not yet include teaching content for it."
            ),
        )

    # A title, an agenda line, a bullet. Keyword presence is not evidence.
    if explanatory < MIN_EXPLANATORY_WORDS:
        return EvidenceAssessment(
            support_status=SupportStatus.MENTION_ONLY,
            answerability=Answerability.INSUFFICIENT,
            reason_code=ReasonCode.MENTION_WITHOUT_EXPLANATION,
            confidence=0.3,
            supporting=usable,
            supported_aspects=found,
            missing_aspects=["detailed explanation"],
            explanation=(
                "This topic appears in your uploaded material, but the source "
                "does not contain enough explanation to answer from it."
            ),
        )

    # Answering the supported part and naming the gap beats refusing outright.
    if coverage < MIN_SUPPORT_COVERAGE or (wants_teaching and missing):
        return EvidenceAssessment(
            support_status=SupportStatus.PARTIALLY_SUPPORTED,
            answerability=Answerability.PARTIAL,
            reason_code=ReasonCode.PARTIAL_COVERAGE,
            confidence=round(coverage, 2),
            supporting=usable,
            supported_aspects=found,
            missing_aspects=missing,
            explanation=(
                "Your materials cover part of this question. The remainder is "
                "not present in the uploaded sources."
            ),
        )

    mean_confidence = sum(r.extraction_confidence for r in usable) / len(usable)
    return EvidenceAssessment(
        support_status=SupportStatus.FULLY_SUPPORTED,
        answerability=Answerability.SUFFICIENT,
        reason_code=ReasonCode.SUFFICIENT_EVIDENCE,
        confidence=round(min(1.0, coverage * mean_confidence), 2),
        supporting=usable,
        supported_aspects=found,
        explanation="The uploaded course materials support this answer.",
    )
