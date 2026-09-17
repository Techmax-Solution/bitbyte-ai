"""Title normalisation.

Two keys, deliberately different in strength, because two jobs pull in opposite
directions:

- **`merge_key`** is conservative. Equality means the two strings are the same
  title written the same way, so they can be combined silently.
- **`match_key`** is aggressive. It folds spelling variants, plurals and
  qualifiers. Equality means the two titles are *probably* the same topic.

The asymmetry is the point. When reconciling a new proposal against a map the
student has already confirmed, recognising their topic is what we want, so the
aggressive key is right. When two titles appear in the same proposal, merging
them would destroy a distinction the lecturer may have intended, so the
aggressive key only raises a *candidate* for the student to judge.

One key would force a single answer to both questions, and either choice would
be wrong half the time.
"""

from __future__ import annotations

import re
import unicodedata

# Leading numbering and labels that identify position in a document rather than
# subject matter. "Week 3 - Multiplication" and "Multiplication" are the same
# topic; the week is where it sits in the term, not what it is about.
_LEADING_LABEL = re.compile(
    r"^\s*(?:"
    r"(?:module|unit|week|part|chapter|section|lecture|topic|lesson)\s*"
    r"[\dIVXLC]*\s*[:.\-–—)]*"
    r"|[\dIVXLC]+\s*[:.\-–—)]+"
    r"|[-•*‣◦]"
    r")\s*",
    re.IGNORECASE,
)

# Words that qualify a topic without changing which topic it is. "Introduction
# to SQL" and "SQL" are the same subject at different depths, and a student who
# renamed one to the other has not changed the topic.
_QUALIFIERS = frozenset(
    """a an the introduction intro to of basics basic fundamentals fundamental
    advanced overview review revision essentials essential principles
    foundations foundation understanding applied practical theory""".split()
)

_PUNCTUATION = re.compile(r"[^\w\s]+", re.UNICODE)
_WHITESPACE = re.compile(r"\s+")

# British/American and noun/verb spelling pairs that differ by one letter and
# mean the same thing. Applied as suffix rules rather than a word list so they
# generalise past the handful anyone would think to enumerate.
_SPELLING_RULES = (
    ("isation", "ization"),
    ("isations", "izations"),
    ("ise", "ize"),
    ("ised", "ized"),
    ("ises", "izes"),
    ("ising", "izing"),
    ("yse", "yze"),
    ("ysed", "yzed"),
    ("yses", "yzes"),
    ("ysing", "yzing"),
    ("our", "or"),
    ("ours", "ors"),
    ("re", "er"),
    ("ogue", "og"),
    ("ll", "l"),
)


def strip_label(title: str) -> str:
    """Remove leading numbering or a week/module label.

    Repeated, because real material stacks them: "Module 2: 3. SQL Joins".
    """
    previous = None
    current = title.strip()
    while current != previous:
        previous = current
        current = _LEADING_LABEL.sub("", current, count=1).strip()
    return current


def merge_key(title: str) -> str:
    """Conservative key. Equality means the same title, safe to combine.

    Folds only what cannot change meaning: case, punctuation, whitespace and
    document numbering. "SQL Joins" and "sql joins." collapse; "Normalisation"
    and "Normalization" deliberately do not.
    """
    text = unicodedata.normalize("NFKC", strip_label(title)).casefold()
    text = _PUNCTUATION.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()


def _fold_spelling(token: str) -> str:
    """Normalise a token's spelling variant to one arbitrary side.

    Which side wins does not matter; only that both sides land together.
    """
    for british, american in _SPELLING_RULES:
        if token.endswith(british) and len(token) > len(british) + 1:
            return token[: -len(british)] + american
    return token


def _singularise(token: str) -> str:
    """Crude plural fold.

    Deliberately shallow: over-stemming merges genuinely different topics, and
    a missed plural only costs a duplicate *candidate* the student can dismiss.
    """
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("es") and token[-3] in "sxz":
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def canonical_tokens(title: str) -> list[str]:
    """Meaning-bearing tokens, spelling- and plural-folded.

    Qualifiers are dropped unless they are all there is: "Introduction" alone is
    a real heading, and returning nothing for it would make it match everything.
    """
    tokens = [
        _singularise(_fold_spelling(_strip_accents(token)))
        for token in merge_key(title).split()
    ]
    meaningful = [token for token in tokens if token not in _QUALIFIERS]
    return meaningful or tokens


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def match_key(title: str) -> str:
    """Aggressive key. Equality means probably the same topic.

    Used to recognise a student's renamed topic, and to raise duplicate
    candidates. Never used to merge silently, because it folds distinctions a
    lecturer may have meant to keep.
    """
    return " ".join(canonical_tokens(title))


def token_overlap(first: str, second: str) -> float:
    """Dice coefficient over canonical tokens, from 0.0 to 1.0.

    Dice rather than Jaccard because topic titles are short: with two or three
    tokens each, Dice's weighting of shared terms tracks human judgement about
    relatedness better than Jaccard's harsher denominator.
    """
    left, right = set(canonical_tokens(first)), set(canonical_tokens(second))
    if not left or not right:
        return 0.0
    return 2 * len(left & right) / (len(left) + len(right))


def is_contained(inner: str, outer: str) -> bool:
    """Whether one title's tokens are a subset of another's.

    "Normalization" inside "Database Normalization". Used as a weak last-resort
    signal, never on its own.
    """
    left, right = set(canonical_tokens(inner)), set(canonical_tokens(outer))
    return bool(left) and bool(right) and left < right


def edit_distance(first: str, second: str) -> int:
    """Damerau-Levenshtein distance, counting a transposition as one edit.

    Transpositions matter here because the errors this catches are typing
    slips in a lecturer's own headings, where "Nomralization" is one mistake
    rather than two.
    """
    if first == second:
        return 0

    previous_row: list[int] = list(range(len(second) + 1))
    before_previous: list[int] = []

    for i, a in enumerate(first, start=1):
        current = [i] + [0] * len(second)
        for j, b in enumerate(second, start=1):
            cost = 0 if a == b else 1
            current[j] = min(
                previous_row[j] + 1,
                current[j - 1] + 1,
                previous_row[j - 1] + cost,
            )
            if (
                i > 1
                and j > 1
                and a == second[j - 2]
                and first[i - 2] == b
            ):
                current[j] = min(current[j], before_previous[j - 2] + cost)
        before_previous, previous_row = previous_row, current

    return previous_row[len(second)]


def acronym_of(title: str) -> str:
    """Initials of a title's meaning-bearing tokens.

    Lets "ACID" be recognised against "Atomicity Consistency Isolation
    Durability" without a dictionary of known acronyms.
    """
    tokens = canonical_tokens(title)
    if len(tokens) < 2:
        return ""
    return "".join(token[0] for token in tokens)
