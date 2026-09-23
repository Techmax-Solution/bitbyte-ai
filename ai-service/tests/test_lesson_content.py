"""Lesson content generation quality — Data Structures scenario."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.api.laravel.lesson_content import (
    LessonTopicContext,
    RankedChunk,
    generate_laravel_lesson_content,
    rank_lesson_chunks,
    validate_lesson_content,
)
from app.jobs.worker import JobFailure
from app.providers.generation import GenerationRequest, GenerationResult


SUBTOPICS = [
    "Overview of data structures",
    "Importance of data structures in computer science",
    "Relationship between data structures and algorithms",
    "Difference between data structures and algorithms",
]

HEADER_UUID = str(uuid4())
OVERVIEW_UUID = str(uuid4())
IMPORTANCE_UUID = str(uuid4())
ALGORITHMS_UUID = str(uuid4())


def _snapshot_chunks() -> list[dict]:
    return [
        {
            "chunk_uuid": HEADER_UUID,
            "heading": "COURSE: DATA STRUCTURES LECTURE I",
            "text": "COURSE: DATA STRUCTURES LECTURE I",
            "page_number": 1,
        },
        {
            "chunk_uuid": HEADER_UUID,  # duplicate header citation
            "heading": "COURSE: DATA STRUCTURES LECTURE I",
            "text": "COURSE: DATA STRUCTURES LECTURE I",
            "page_number": 2,
        },
        {
            "chunk_uuid": OVERVIEW_UUID,
            "heading": "Overview of data structures",
            "text": (
                "A data structure is a specialised format for organising and storing data "
                "so it can be accessed and modified efficiently. Linear structures include "
                "arrays, linked lists, stacks and queues. Non-linear structures include "
                "trees and graphs."
            ),
            "page_number": 3,
        },
        {
            "chunk_uuid": IMPORTANCE_UUID,
            "heading": "Importance of data structures",
            "text": (
                "Data structures matter because they let programs manage large amounts of "
                "information quickly. Choosing the right structure reduces time and memory "
                "cost when searching, inserting or deleting values."
            ),
            "page_number": 4,
        },
        {
            "chunk_uuid": ALGORITHMS_UUID,
            "heading": "Data structures and algorithms",
            "text": (
                "A data structure holds data; an algorithm is a step-by-step procedure that "
                "operates on that data. For example, a sorting algorithm may use an array, "
                "while a shortest-path algorithm typically uses a graph."
            ),
            "page_number": 5,
        },
    ]


def _job(payload: dict) -> SimpleNamespace:
    return SimpleNamespace(payload=payload)


def _base_payload(**topic_extra) -> dict:
    topic = {
        "uuid": str(uuid4()),
        "title": "Introduction to Data Structures",
        "summary": "Foundations: what data structures are and why they matter.",
        "subtopics": list(SUBTOPICS),
    }
    topic.update(topic_extra)
    return {
        "topic": topic,
        "course_map": {"uuid": str(uuid4()), "version": "3"},
        "source_snapshot": {
            "has_course_sources": True,
            "chunks": _snapshot_chunks(),
            "warnings": [],
        },
        "laravel": {"requested_operation": "lesson_content_generation"},
    }


class _StubProvider:
    def __init__(self, text: str = "", configured: bool = True) -> None:
        self._text = text
        self._configured = configured
        self.calls = 0

    @property
    def is_configured(self) -> bool:
        return self._configured

    def generate(self, request: GenerationRequest) -> GenerationResult:
        self.calls += 1
        return GenerationResult(text=self._text, model="stub", finish_reason="stop")


def test_header_chunks_are_demoted_and_explanatory_chunks_selected() -> None:
    topic = LessonTopicContext(
        title="Introduction to Data Structures",
        subtopics=list(SUBTOPICS),
    )
    ranked = rank_lesson_chunks(_snapshot_chunks(), topic)

    uuids = [c.chunk_uuid for c in ranked]
    assert HEADER_UUID not in uuids or all(
        c.chunk_uuid != HEADER_UUID or c.low_info for c in ranked
    )
    assert OVERVIEW_UUID in uuids
    assert IMPORTANCE_UUID in uuids
    assert ALGORITHMS_UUID in uuids
    # Substantive chunks outrank the banner.
    assert ranked[0].chunk_uuid != HEADER_UUID


def test_evidence_composed_lesson_covers_subtopics_without_filler() -> None:
    result = generate_laravel_lesson_content(
        _job(_base_payload()),
        provider=_StubProvider(configured=False),
    )

    assert result["title"].startswith("Lesson:")
    assert "blocks" in result
    assert result["estimated_minutes"] >= 8
    bodies = " ".join(b["body"] for b in result["blocks"]).lower()
    assert "read the definition" not in bodies
    assert "study the explanation" not in bodies
    assert "a concrete case that illustrates" not in bodies
    for subtopic in SUBTOPICS:
        assert any(
            subtopic.lower() in (b.get("title") or "").lower()
            or subtopic.lower() in (b.get("body") or "").lower()
            for b in result["blocks"]
        )

    grounded = [
        b for b in result["blocks"] if b["grounding_type"] in {"course_grounded", "mixed"}
    ]
    assert grounded
    for block in grounded:
        assert block["source_refs"]
        for ref in block["source_refs"]:
            assert ref["chunk_uuid"]
            assert ref["chunk_uuid"] != "null"
            assert ref["chunk_uuid"] in {
                OVERVIEW_UUID,
                IMPORTANCE_UUID,
                ALGORITHMS_UUID,
                HEADER_UUID,
            }
            # Prefer not citing the header as sole evidence for teaching blocks.
            if block["block_type"] in {"definition", "explanation", "example"}:
                assert ref["chunk_uuid"] != HEADER_UUID


def test_null_chunk_uuid_is_rejected() -> None:
    topic = LessonTopicContext(
        title="Introduction to Data Structures",
        subtopics=list(SUBTOPICS),
    )
    evidence = rank_lesson_chunks(_snapshot_chunks(), topic)
    bad = {
        "title": "Lesson: Introduction to Data Structures",
        "objective": "Learn data structures",
        "estimated_minutes": 12,
        "warnings": [],
        "blocks": [
            {
                "external_block_id": "lesson-block-1",
                "block_type": "introduction",
                "sequence": 1,
                "title": "Welcome",
                "body": "x" * 100,
                "estimated_seconds": 60,
                "grounding_type": "course_grounded",
                "source_refs": [{"chunk_uuid": None}],
            },
            {
                "external_block_id": "lesson-block-2",
                "block_type": "summary",
                "sequence": 2,
                "title": "Summary",
                "body": "y" * 100,
                "estimated_seconds": 60,
                "grounding_type": "supplementary",
                "source_refs": [],
            },
        ],
    }
    failures = validate_lesson_content(bad, topic, evidence)
    assert any("null_chunk_uuid" in f for f in failures)


def test_heading_only_chunk_is_not_false_grounding() -> None:
    topic = LessonTopicContext(
        title="Introduction to Data Structures",
        subtopics=list(SUBTOPICS),
    )
    evidence = [
        RankedChunk(
            chunk_uuid=HEADER_UUID,
            text="COURSE: DATA STRUCTURES LECTURE I",
            heading="COURSE: DATA STRUCTURES LECTURE I",
            score=0.0,
            low_info=True,
        )
    ]
    bad = {
        "title": "Lesson: Introduction to Data Structures",
        "objective": "Learn",
        "estimated_minutes": 10,
        "warnings": [],
        "blocks": [
            {
                "external_block_id": "lesson-block-1",
                "block_type": "definition",
                "sequence": 1,
                "title": "Definition",
                "body": (
                    "A data structure is a way of organising data in computer science "
                    "so algorithms can operate efficiently on collections of values."
                ),
                "estimated_seconds": 60,
                "grounding_type": "course_grounded",
                "source_refs": [{"chunk_uuid": HEADER_UUID}],
            },
            {
                "external_block_id": "lesson-block-2",
                "block_type": "summary",
                "sequence": 2,
                "title": "Summary",
                "body": "You reviewed overview, importance, algorithms and differences.",
                "estimated_seconds": 60,
                "grounding_type": "supplementary",
                "source_refs": [],
            },
        ],
    }
    failures = validate_lesson_content(bad, topic, evidence)
    assert any("false_grounding" in f for f in failures)


def test_filler_templates_fail_validation() -> None:
    topic = LessonTopicContext(
        title="Introduction to Data Structures",
        subtopics=list(SUBTOPICS),
    )
    evidence = rank_lesson_chunks(_snapshot_chunks(), topic)
    bad = {
        "title": "Lesson: Introduction to Data Structures",
        "objective": "Learn",
        "estimated_minutes": 10,
        "warnings": [],
        "blocks": [
            {
                "external_block_id": "lesson-block-1",
                "block_type": "step_by_step",
                "sequence": 1,
                "title": "Steps",
                "body": "1. Read the definition.\n2. Study the explanation.\n3. Check the example.",
                "estimated_seconds": 60,
                "grounding_type": "supplementary",
                "source_refs": [],
            },
            {
                "external_block_id": "lesson-block-2",
                "block_type": "example",
                "sequence": 2,
                "title": "Example",
                "body": "A concrete case that illustrates Introduction to Data Structures.",
                "estimated_seconds": 60,
                "grounding_type": "supplementary",
                "source_refs": [],
            },
            {
                "external_block_id": "lesson-block-3",
                "block_type": "summary",
                "sequence": 3,
                "title": "Summary",
                "body": "Done with the topic for now after a short review of the outline.",
                "estimated_seconds": 60,
                "grounding_type": "supplementary",
                "source_refs": [],
            },
        ],
    }
    failures = validate_lesson_content(bad, topic, evidence)
    assert any("filler" in f for f in failures)


def test_metadata_topic_title_fails_the_job() -> None:
    payload = _base_payload()
    payload["topic"]["title"] = "COURSE: DATA STRUCTURES LECTURE I"
    with pytest.raises(JobFailure) as raised:
        generate_laravel_lesson_content(
            _job(payload),
            provider=_StubProvider(configured=False),
        )
    assert raised.value.code == "lesson_quality_failed"


def test_llm_json_path_preserves_contract_shape() -> None:
    good_json = {
        "title": "Lesson: Introduction to Data Structures",
        "objective": "Explain data structures and how they relate to algorithms.",
        "estimated_minutes": 14,
        "warnings": [],
        "blocks": [
            {
                "external_block_id": "lesson-block-1",
                "block_type": "introduction",
                "sequence": 1,
                "title": "Welcome",
                "body": (
                    "Today we study Introduction to Data Structures so you can explain "
                    "how information is organised before algorithms process it."
                ),
                "estimated_seconds": 50,
                "grounding_type": "supplementary",
                "source_refs": [],
            },
            {
                "external_block_id": "lesson-block-2",
                "block_type": "definition",
                "sequence": 2,
                "title": "Overview of data structures",
                "body": (
                    "A data structure is a specialised format for organising and storing "
                    "data so it can be accessed efficiently. Linear examples include "
                    "arrays and queues; non-linear examples include trees and graphs."
                ),
                "estimated_seconds": 70,
                "grounding_type": "course_grounded",
                "source_refs": [{"chunk_uuid": OVERVIEW_UUID}],
            },
            {
                "external_block_id": "lesson-block-3",
                "block_type": "explanation",
                "sequence": 3,
                "title": "Importance of data structures in computer science",
                "body": (
                    "Data structures matter because they let programs manage large amounts "
                    "of information quickly, reducing time and memory cost."
                ),
                "estimated_seconds": 70,
                "grounding_type": "course_grounded",
                "source_refs": [{"chunk_uuid": IMPORTANCE_UUID}],
            },
            {
                "external_block_id": "lesson-block-4",
                "block_type": "explanation",
                "sequence": 4,
                "title": "Relationship between data structures and algorithms",
                "body": (
                    "Algorithms operate on data structures: a sorting routine may use an "
                    "array while a shortest-path method typically uses a graph."
                ),
                "estimated_seconds": 70,
                "grounding_type": "course_grounded",
                "source_refs": [{"chunk_uuid": ALGORITHMS_UUID}],
            },
            {
                "external_block_id": "lesson-block-5",
                "block_type": "explanation",
                "sequence": 5,
                "title": "Difference between data structures and algorithms",
                "body": (
                    "A data structure holds data; an algorithm is the step-by-step procedure "
                    "that transforms or queries that data. Keep the container and the recipe "
                    "distinct when you revise."
                ),
                "estimated_seconds": 70,
                "grounding_type": "mixed",
                "source_refs": [{"chunk_uuid": ALGORITHMS_UUID}],
            },
            {
                "external_block_id": "lesson-block-6",
                "block_type": "summary",
                "sequence": 6,
                "title": "Summary",
                "body": (
                    "You covered overview, importance, the relationship with algorithms, "
                    "and the difference between a structure and an algorithm. Explain each "
                    "subtopic aloud once without notes."
                ),
                "estimated_seconds": 55,
                "grounding_type": "supplementary",
                "source_refs": [],
            },
        ],
    }
    import json

    provider = _StubProvider(text=json.dumps(good_json), configured=True)
    result = generate_laravel_lesson_content(_job(_base_payload()), provider=provider)

    assert provider.calls == 1
    assert set(result) >= {
        "title",
        "objective",
        "estimated_minutes",
        "warnings",
        "blocks",
    }
    assert all(
        set(b)
        >= {
            "external_block_id",
            "block_type",
            "sequence",
            "title",
            "body",
            "grounding_type",
            "estimated_seconds",
            "source_refs",
        }
        for b in result["blocks"]
    )
