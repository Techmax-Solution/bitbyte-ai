"""Reading a concept out of source text."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.retrieval.evidence import _STOPWORDS

# Simple on purpose: a split abbreviation costs a short sentence, not a wrong one.
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")

# Reproduced, not reused: stopwords mark where one idea ends and the next begins.
_TOKEN = re.compile(r"[a-z0-9_+\-*/=<>^]+")

# The retrieval layer's list, so tutor and resolver agree on a content word.
_EXTRA_STOPWORDS = frozenset(
    """also always any because but each either if into just like may might
    must now often other rather same should since so some
    still such than though thus until very we while whose
    yet all both been being had has have here more most much one two three
    another give given gives take takes use used uses using make makes made"""
    .split()
)

# Negation only: requiring "both" would mark "it joins two tables" as nothing.
_NEGATION = frozenset(
    "no not never none without neither nor cannot non unless except".split()
)

# A sentence saying what something "returns" teaches; "was covered last week" does not.
_DEFINING_MARKERS = re.compile(
    r"\b(is|are|means|refers to|returns?|produces?|keeps?|gives?|yields?|"
    r"consists? of|defined as|contains?|combines?|selects?|joins?|matches?|"
    r"describes?|represents?|equals?)\b",
    re.IGNORECASE,
)


def sentences(text: str) -> list[str]:
    """Split source text into sentences, dropping empty fragments."""
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]


def stem(token: str) -> str:
    """A crude common form for comparing two words."""
    lowered = token.lower()
    for suffix in ("ing", "ies", "es", "ed", "s"):
        if lowered.endswith(suffix) and len(lowered) - len(suffix) >= 3:
            lowered = (
                lowered[: -len(suffix)] + "y"
                if suffix == "ies"
                else lowered[: -len(suffix)]
            )
            break
    if len(lowered) >= 4 and lowered.endswith("e"):
        lowered = lowered[:-1]
    return lowered


def is_content_word(token: str) -> bool:
    """Whether a token carries topical meaning."""
    if token in _NEGATION:
        return True
    if token in _STOPWORDS or token in _EXTRA_STOPWORDS:
        return False
    return len(token) > 2 or any(c.isdigit() for c in token) or not token.isalpha()


def content_terms(text: str) -> list[str]:
    """Topical words, in order, with stopwords removed."""
    return [t for t in _TOKEN.findall(text.lower()) if is_content_word(t)]


def stems(text: str) -> set[str]:
    """The comparable forms of every content word in a piece of text."""
    return {stem(t) for t in content_terms(text)}


def _subject_position(sentence: str, subject_stems: set[str]) -> int:
    """How far into a sentence the subject first appears."""
    tokens = [stem(t) for t in _TOKEN.findall(sentence.lower())]
    for index, token in enumerate(tokens):
        if token in subject_stems:
            return index
    return len(tokens)


def defining_sentence(text: str, subject: str, strict: bool = False) -> str:
    """The sentence in this text that best defines the subject."""
    candidates = sentences(text)
    if not candidates:
        return ""

    subject_stems = stems(subject)
    named = [
        s for s in candidates if subject_stems and subject_stems <= stems(s)
    ]
    if not named and strict:
        return ""
    if not named:
        # Partial name match: "inner join" against a sentence saying "joins".
        named = [
            s
            for s in candidates
            if subject_stems and subject_stems & stems(s)
        ]

    if named:
        return min(
            named,
            key=lambda s: (
                0 if _DEFINING_MARKERS.search(s) else 1,
                _subject_position(s, subject_stems),
                -len(s.split()),
            ),
        )
    if strict:
        return ""
    return max(candidates, key=lambda s: len(s.split()))


@dataclass(frozen=True)
class ConceptPart:
    """One part of a definition: a run of content words that belong together."""

    label: str
    terms: tuple[str, ...]
    keys: frozenset[str]
    # All must be present in an answer: they are what the part asserts.
    required: frozenset[str] = frozenset()
    # Multi-word parts are clauses; a single word is usually an object.
    is_essential: bool = True

    def matches(self, answer_keys: set[str]) -> bool:
        """Whether an answer contains this part."""
        if self.required and not self.required <= answer_keys:
            return False
        ordinary = self.keys - self.required
        return bool((ordinary or self.keys) & answer_keys)


def concept_parts(
    sentence: str, exclude: str = "", limit: int = 4
) -> list[ConceptPart]:
    """Break a definition into the ideas it is made of."""
    excluded = stems(exclude) if exclude else set()

    runs: list[list[str]] = []
    current: list[str] = []
    for token in _TOKEN.findall(sentence.lower()):
        if not is_content_word(token):
            if current:
                runs.append(current)
                current = []
            continue
        current.append(token)
    if current:
        runs.append(current)

    parts: list[ConceptPart] = []
    for run in runs:
        kept = [t for t in run if stem(t) not in excluded]
        if not kept:
            continue
        keys = frozenset(stem(t) for t in kept)
        parts.append(
            ConceptPart(
                label=" ".join(kept),
                terms=tuple(kept),
                keys=keys,
                required=frozenset(stem(t) for t in kept if t in _NEGATION),
                is_essential=len(kept) > 1,
            )
        )

    # Longest first: the part with the most to say is worth telling a student.
    parts.sort(key=lambda p: (-len(p.terms), p.label))
    selected = parts[:limit]

    # Where nothing qualified as substantive, everything counts.
    if selected and not any(p.is_essential for p in selected):
        selected = [
            ConceptPart(p.label, p.terms, p.keys, p.required, is_essential=True)
            for p in selected
        ]
    return selected


def score_against(parts: list[ConceptPart], answer: str) -> tuple[int, int]:
    """How much of a definition an answer contains: matched, and total."""
    if not parts:
        return 0, 0
    answer_keys = stems(answer)
    matched = sum(1 for part in parts if part.matches(answer_keys))
    return matched, len(parts)


def distinctive_keys(parts: list[ConceptPart], against: list[ConceptPart]) -> set[str]:
    """The comparable forms this definition has and another does not."""
    mine: set[str] = set()
    for part in parts:
        mine |= set(part.keys)
    theirs: set[str] = set()
    for part in against:
        theirs |= set(part.keys)
    return mine - theirs


def overlap(text: str, keys: set[str]) -> set[str]:
    """Which of these comparable forms appear in a piece of text."""
    return stems(text) & keys


_NON_ANSWERS = re.compile(
    r"^\s*(i\s*(do\s*not|don'?t)\s*know|idk|no\s*idea|not\s*sure|dunno|\?+|"
    r"n/?a|skip|pass)\s*[.!?]*\s*$",
    re.IGNORECASE,
)


def is_non_answer(text: str) -> bool:
    """Whether a response declines to answer rather than answering wrongly."""
    return bool(_NON_ANSWERS.match(text or ""))


def slug(text: str) -> str:
    """A stable identifier fragment for a concept name."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


# --- turning a statement into a question ------------------------------------------

# Subject-verb-object to an interrogative. Shared by flashcards and assessment.
PREDICATES: tuple[tuple[str, str, str], ...] = (
    (r"\breturns?\b", "What {head}does {subject} return?", "returns"),
    (r"\bkeeps?\b", "What {head}does {subject} keep?", "keeps"),
    (r"\bstands\s+for\b", "What does {subject} stand for?", "stands for"),
    (r"\bcombines?\b", "What does {subject} combine?", "combines"),
    (r"\breduces?\b", "What does {subject} reduce?", "reduces"),
    (r"\bensures?\b", "What does {subject} ensure?", "ensures"),
    (r"\bproduces?\b", "What does {subject} produce?", "produces"),
    (r"\bexcludes?\b", "What does {subject} exclude?", "excludes"),
    (r"\bcontains?\b", "What does {subject} contain?", "contains"),
    (r"\bconsists\s+of\b", "What does {subject} consist of?", "consists of"),
    (r"\bmeans?\b", "What does {subject} mean?", "means"),
    (r"\brefers\s+to\b", "What does {subject} refer to?", "refers to"),
    (r"\b(?:is|are)\s+used\s+to\b", "What is {subject} used to do?", "is used to"),
    (r"\b(?:is|are)\b", "What is {subject}?", "is"),
)


def concept_present(concept: str, corpus: str) -> bool:
    """Whether the material actually discusses a named concept."""
    normalised = " ".join(corpus.lower().split())
    words = concept.strip().split()
    if len(words) > 1:
        return " ".join(concept.lower().split()) in normalised
    return bool(stems(concept) & stems(corpus))


def split_predicate(sentence: str, subject: str) -> tuple[str, str, str] | None:
    """Break a sentence into subject, verb template and object."""
    subject_keys = stems(subject)
    for pattern, template, _verb in PREDICATES:
        match = re.search(pattern, sentence, re.IGNORECASE)
        if match is None:
            continue
        before = sentence[: match.start()].strip()
        after = sentence[match.end() :].strip()
        if not after or len(after.split()) < 2:
            continue
        # The whole name: "A LEFT JOIN keeps..." is not a sentence about INNER JOIN.
        if subject_keys and not (subject_keys <= stems(before)):
            continue
        if len(before.split()) > 12:
            continue
        return before or subject, template, after
    return None


def similarity(left: set[str], right: set[str]) -> float:
    """Jaccard overlap of two term sets."""
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)
