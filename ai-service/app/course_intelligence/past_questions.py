"""Past exam papers, tagged to topics."""

from __future__ import annotations

import re

import structlog

from app.core.enums import MaterialType
from app.course_intelligence.candidates import TopicCandidate
from app.course_intelligence.schemas import SourceReference
from app.course_intelligence.vocabulary import merge_key
from app.documents.source_units import SourceUnit

logger = structlog.get_logger(__name__)

# A line that starts a question. Papers number them in every style anyone has
# ever thought of, so this is deliberately generous.
_QUESTION_START = re.compile(
    r"^\s*(?:"
    r"(?:question|q)\s*\.?\s*\d+"
    r"|\d+\s*[.)]"
    r"|\([a-z]\)"
    r"|[a-z]\s*[.)]"
    r")\s+",
    re.IGNORECASE,
)

_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")


class TopicExamHistory:
    """Where and how often one topic has been examined."""

    def __init__(self, topic_key: str) -> None:
        self.topic_key = topic_key
        self.references: list[SourceReference] = []
        self._papers: set[str] = set()

    def record(self, reference: SourceReference) -> None:
        self.references.append(reference)
        self._papers.add(str(reference.material_uuid))

    @property
    def paper_count(self) -> int:
        return len(self._papers)

    @property
    def question_count(self) -> int:
        return len(self.references)

    def describe(self) -> str:
        """A sentence a student can read, stating only what was observed."""
        if not self.references:
            return ""
        papers = "paper" if self.paper_count == 1 else "papers"
        questions = "question" if self.question_count == 1 else "questions"
        return (
            f"Appeared in {self.question_count} {questions} across "
            f"{self.paper_count} of your past {papers}."
        )


def _title_pattern(title: str) -> re.Pattern[str] | None:
    tokens = merge_key(title).split()
    if not tokens:
        return None
    parts = [re.escape(token) for token in tokens]
    if not tokens[-1].endswith("s"):
        parts[-1] += "(?:s|es)?"
    return re.compile(r"\b" + r"\W+".join(parts) + r"\b", re.IGNORECASE)


def _questions(unit: SourceUnit) -> list[str]:
    """Split a paper into questions, falling back to sentences."""
    lines = unit.normalized_text.split("\n")
    blocks: list[list[str]] = []

    for line in lines:
        if _QUESTION_START.match(line) or not blocks:
            blocks.append([line])
        else:
            blocks[-1].append(line)

    if len(blocks) > 1:
        return [" ".join(block).strip() for block in blocks if " ".join(block).strip()]

    return [s.strip() for s in _SENTENCE.split(unit.normalized_text) if s.strip()]


def tag_past_questions(
    candidates: list[TopicCandidate], units: list[SourceUnit]
) -> dict[str, TopicExamHistory]:
    """Record which topics each past paper examined."""
    papers = [
        unit for unit in units if unit.material_type is MaterialType.PAST_QUESTIONS
    ]
    if not papers:
        return {}

    patterns = {
        candidate.key: pattern
        for candidate in candidates
        if (pattern := _title_pattern(candidate.title)) is not None
    }

    history: dict[str, TopicExamHistory] = {}

    for unit in papers:
        for question in _questions(unit):
            for key, pattern in patterns.items():
                if not pattern.search(question):
                    continue

                excerpt = " ".join(question.split())
                history.setdefault(key, TopicExamHistory(key)).record(
                    SourceReference(
                        material_uuid=unit.material_uuid,
                        source_unit_uuids=[unit.uuid],
                        locator=unit.citation(),
                        heading_path=unit.heading_path or unit.heading,
                        material_type=unit.material_type.value,
                        reliability=unit.reliability().value,
                        excerpt=(
                            excerpt[:237] + "..." if len(excerpt) > 240 else excerpt
                        ),
                    )
                )

    logger.info(
        "past_questions.tagged",
        papers=len({str(unit.material_uuid) for unit in papers}),
        topics_examined=len(history),
    )
    return history
