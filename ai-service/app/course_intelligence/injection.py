"""Instruction-shaped text in course material."""

from __future__ import annotations

import re

# Patterns that are about the system rather than the subject. Each targets a
# phrasing that has no plausible reading as an academic heading.
_INSTRUCTION_PATTERNS = (
    # Classic override attempts.
    re.compile(
        r"\b(ignore|disregard|forget|override)\b[^.]{0,40}"
        r"\b(instruction|instructions|prompt|prompts|rule|rules|above|previous|prior)\b",
        re.IGNORECASE,
    ),
    # Role reassignment.
    re.compile(r"\byou\s+(are|must|should|will)\s+now\b", re.IGNORECASE),
    re.compile(r"^\s*(system|assistant|user)\s*:", re.IGNORECASE | re.MULTILINE),
    # Direct manipulation of the course structure.
    re.compile(
        r"\b(add|include|insert|append|remove|delete|drop)\b[^.]{0,60}"
        r"\bto\s+(this|the|my)\s+course\b",
        re.IGNORECASE,
    ),
    # Attempts to extract configuration.
    re.compile(
        r"\b(reveal|print|output|show|repeat)\b[^.]{0,40}"
        r"\b(system\s+prompt|instructions|secrets?|api\s*key)\b",
        re.IGNORECASE,
    ),
    # Chat-template and tool-call markers that have no place in a heading.
    re.compile(r"<\|.*?\|>"),
)

# Material mimicking them is trying to break out of the data channel.
# Imported rather than duplicated so the two cannot drift apart.
try:  # pragma: no cover - import guard only
    from app.retrieval.answering import _SOURCE_CLOSE, _SOURCE_OPEN

    _DELIMITERS: tuple[str, ...] = (_SOURCE_OPEN, _SOURCE_CLOSE)
except ImportError:  # pragma: no cover
    _DELIMITERS = ()


def looks_like_instruction(text: str) -> bool:
    """Whether a line is addressed to the system rather than describing a topic."""
    if not text or not text.strip():
        return False

    if any(delimiter and delimiter in text for delimiter in _DELIMITERS):
        return True

    return any(pattern.search(text) for pattern in _INSTRUCTION_PATTERNS)


def describe(text: str) -> str:
    """A short, safe reason for the audit trail."""
    if any(delimiter and delimiter in text for delimiter in _DELIMITERS):
        return "source_delimiter_mimicry"
    for pattern in _INSTRUCTION_PATTERNS:
        if pattern.search(text):
            return "instruction_shaped_text"
    return ""
