"""Deterministic Laravel study roadmap / replan from inline snapshots."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

from app.jobs.worker import JobFailure


def _parse_date(value: Any, fallback: date) -> date:
    if value is None or value == "":
        return fallback
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return fallback


def _topo_topics(topics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_uuid = {
        str(t.get("uuid")): t
        for t in topics
        if isinstance(t, dict) and str(t.get("uuid") or "").strip()
    }
    ordered: list[dict[str, Any]] = []
    visiting: set[str] = set()
    placed: set[str] = set()

    def visit(topic_uuid: str) -> None:
        if topic_uuid in placed or topic_uuid in visiting:
            return
        topic = by_uuid.get(topic_uuid)
        if topic is None:
            return
        visiting.add(topic_uuid)
        prereqs = topic.get("prerequisite_topic_uuids") or []
        if isinstance(prereqs, list):
            for pre in prereqs:
                visit(str(pre))
        visiting.discard(topic_uuid)
        placed.add(topic_uuid)
        ordered.append(topic)

    for topic in sorted(
        by_uuid.values(),
        key=lambda t: int(t.get("sequence") or 0),
    ):
        visit(str(topic.get("uuid")))

    return ordered


def _preferred_duration(snapshot: dict[str, Any]) -> int:
    windows = snapshot.get("availability_windows")
    preferred = 45
    if isinstance(windows, list):
        for window in windows:
            if not isinstance(window, dict):
                continue
            mins = window.get("preferred_session_minutes")
            if isinstance(mins, int) and mins > 0:
                preferred = mins
                break
    return max(5, min(preferred, 480))


def _completed_pairs(snapshot: dict[str, Any]) -> set[str]:
    pairs: set[str] = set()
    raw = snapshot.get("completed_topic_activity_pairs")
    if isinstance(raw, list):
        for item in raw:
            text = str(item or "").strip()
            if text:
                pairs.add(text)
    completed = snapshot.get("completed_items")
    if isinstance(completed, list):
        for item in completed:
            if not isinstance(item, dict):
                continue
            topic = str(item.get("topic_uuid") or "").strip()
            activity = str(item.get("activity_type") or "").strip()
            if topic and activity:
                pairs.add(f"{topic}|{activity}")
    return pairs


def generate_laravel_study_roadmap(job: Any) -> dict[str, Any]:
    payload = job.payload if isinstance(job.payload, dict) else {}
    snapshot = payload.get("source_snapshot") if isinstance(payload.get("source_snapshot"), dict) else {}
    operation = str(
        (payload.get("laravel") or {}).get("requested_operation")
        or payload.get("requested_operation")
        or "study_roadmap_generation"
    )
    is_replan = operation == "study_roadmap_replanning"

    topics_raw = snapshot.get("topics") if isinstance(snapshot.get("topics"), list) else []
    topics = [t for t in topics_raw if isinstance(t, dict) and str(t.get("uuid") or "").strip()]
    if not topics:
        raise JobFailure(
            code="insufficient_availability",
            detail="source_snapshot.topics is empty",
            retryable=False,
        )

    period = snapshot.get("planning_period") if isinstance(snapshot.get("planning_period"), dict) else {}
    today = _parse_date(snapshot.get("current_date"), date.today())
    start = _parse_date(period.get("start_date"), today)
    target = _parse_date(period.get("target_date"), start + timedelta(days=21))
    if target < start:
        target = start

    duration = _preferred_duration(snapshot)
    completed = _completed_pairs(snapshot) if is_replan else set()
    ordered = _topo_topics(topics)

    # Prefer unfinished / missed work on replan.
    priority_uuids: set[str] = set()
    if is_replan:
        for key in ("missed_items", "skipped_items", "incomplete_items"):
            rows = snapshot.get(key)
            if not isinstance(rows, list):
                continue
            for row in rows:
                if isinstance(row, dict) and row.get("topic_uuid"):
                    priority_uuids.add(str(row["topic_uuid"]))

    if priority_uuids:
        ordered = sorted(
            ordered,
            key=lambda t: (0 if str(t.get("uuid")) in priority_uuids else 1, int(t.get("sequence") or 0)),
        )

    items: list[dict[str, Any]] = []
    sequence = 1
    day = start
    span_days = max(0, (target - start).days)

    for topic in ordered:
        topic_uuid = str(topic.get("uuid"))
        title = str(topic.get("title") or "topic").strip() or "topic"

        learn_key = f"{topic_uuid}|learn_topic"
        review_key = f"{topic_uuid}|review_topic"

        if learn_key not in completed:
            items.append(
                {
                    "topic_uuid": topic_uuid,
                    "activity_type": "learn_topic",
                    "planned_date": day.isoformat(),
                    "planned_start_time": None,
                    "planned_end_time": None,
                    "estimated_duration_minutes": duration,
                    "priority": "high" if topic_uuid in priority_uuids else "normal",
                    "sequence": sequence,
                    "rationale": (
                        f"Reschedule learn for {title}."
                        if is_replan and topic_uuid in priority_uuids
                        else f"Learn {title} before dependent topics."
                    ),
                }
            )
            sequence += 1
            if day < target:
                day = day + timedelta(days=1 if span_days >= len(ordered) else 0)
                if day > target:
                    day = target

        if review_key not in completed:
            items.append(
                {
                    "topic_uuid": topic_uuid,
                    "activity_type": "review_topic",
                    "planned_date": day.isoformat(),
                    "planned_start_time": None,
                    "planned_end_time": None,
                    "estimated_duration_minutes": max(5, min(duration, 60)),
                    "priority": "normal",
                    "sequence": sequence,
                    "rationale": f"Review {title} to reinforce coverage.",
                }
            )
            sequence += 1
            if day < target:
                day = min(target, day + timedelta(days=1))

        if len(items) >= 200:
            break

    if not items:
        raise JobFailure(
            code="insufficient_availability",
            detail="No remaining roadmap items to schedule",
            retryable=False,
        )

    course = payload.get("course") if isinstance(payload.get("course"), dict) else {}
    course_name = str(course.get("name") or "course")
    summary = (
        f"Replanned {len(items)} item(s) for {course_name} through {target.isoformat()}."
        if is_replan
        else f"Planned {len(items)} item(s) for {course_name} through {target.isoformat()}."
    )

    return {
        "roadmap": {
            "summary": summary,
            "item_count": len(items),
        },
        "items": items,
        "is_demo": False,
        "generated_at": datetime.utcnow().isoformat() + "Z",
    }
