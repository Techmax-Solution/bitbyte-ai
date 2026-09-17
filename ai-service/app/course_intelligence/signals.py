"""Teaching signals.

Whether material *explains* a topic, as opposed to merely naming it.

The naive measure is volume, and it is wrong in both directions. Two concise
slides carrying a definition and a worked example teach a topic perfectly well.
Fifty paragraphs that mention it in passing teach nothing. Counting words would
score those the wrong way round.

So this counts **kinds** of teaching instead: does anything define the topic,
explain why, show an example, lay out a procedure, contrast it with something
else, enumerate its properties? A topic supported by four different kinds of
explanation is taught from several angles. One supported by forty sentences of
the same kind is not.

Signals are only counted inside sentences that actually mention the topic.
Without that, a long passage retrieved on weak similarity would contribute its
definitions and examples to a topic it never discusses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

from app.retrieval.evidence import query_terms
from app.retrieval.search import SearchResult


class SignalKind(str, Enum):
    """A way material can teach something."""

    DEFINES = "defines"
    EXPLAINS = "explains"
    EXEMPLIFIES = "exemplifies"
    PROCEDURE = "procedure"
    CONTRASTS = "contrasts"
    ENUMERATES = "enumerates"


# A definition names the thing and says what it is. The patterns below are the
# forms that actually appear in lecture material, rather than every form a
# definition could theoretically take.
_DEFINES = re.compile(
    # "X is a Y" and the bare "X is Y", which is the commonest form in lecture
    # material: "Multiplication is repeated addition." Requiring an article
    # would miss most real definitions.
    r"\b(is|are)\s+(a|an|the)\b"
    r"|\b(is|are|means)\s+\w+"
    r"|\bis\s+defined\s+as\b"
    r"|\brefers?\s+to\b"
    r"|\bis\s+known\s+as\b"
    r"|\bconsists?\s+of\b"
    r"|\bstands\s+for\b",
    re.IGNORECASE,
)

# Causal or consequential language: the material is saying why, not just what.
_EXPLAINS = re.compile(
    r"\bbecause\b|\btherefore\b|\bwhich\s+means\b|\bin\s+other\s+words\b"
    r"|\bthis\s+(allows|means|ensures|prevents)\b|\bthe\s+reason\b"
    r"|\bso\s+that\b|\bas\s+a\s+result\b|\bhence\b",
    re.IGNORECASE,
)

_EXEMPLIFIES = re.compile(
    r"\bfor\s+example\b|\be\.g\.|\bsuch\s+as\b|\bconsider\b|\bsuppose\b"
    r"|\bfor\s+instance\b|\bimagine\b",
    re.IGNORECASE,
)

_PROCEDURE = re.compile(
    r"\bstep\s+\d\b|\bfirst\b.{0,120}\bthen\b"
    r"|\bfollowed\s+by\b|\bin\s+order\s+to\b.{0,60}\bwe\b",
    re.IGNORECASE,
)

_CONTRASTS = re.compile(
    r"\bversus\b|\bvs\.?\b|\bunlike\b|\bdiffers?\s+from\b|\bwhereas\b"
    r"|\brather\s+than\b|\bin\s+contrast\b|\bcompared\s+(to|with)\b"
    r"|\bthe\s+difference\s+between\b",
    re.IGNORECASE,
)

# Worked arithmetic, equations and code are examples even without a cue word.
# "4 x 3 = 4 + 4 + 4 = 12" demonstrates multiplication without saying "for
# example", and refusing to count it would misjudge exactly the material the
# acceptance tests use.
_WORKED = re.compile(
    # "x" is included as a multiplication sign because that is how it is typed
    # in plain text. Requiring digits on both sides keeps it from matching the
    # variable x.
    r"\d+\s*[+\-*/×÷^x]\s*\d+\s*=|[a-zA-Z]\s*=\s*[^=]|\bSELECT\b.+\bFROM\b",
    re.IGNORECASE,
)

_BULLET = re.compile(r"^\s*([-•*‣◦]|\d+[.)])\s+", re.MULTILINE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")

# Content types that are themselves a form of teaching, independent of wording.
_STRUCTURAL_SIGNALS = {
    "formula": SignalKind.EXEMPLIFIES,
    "code": SignalKind.EXEMPLIFIES,
    "table": SignalKind.CONTRASTS,
}


@dataclass
class TeachingSignals:
    """Which kinds of explanation the material offers for one topic."""

    kinds: set[SignalKind] = field(default_factory=set)
    topic_sentences: int = 0
    words_about_topic: int = 0
    materials: set[str] = field(default_factory=set)
    has_unread_visual: bool = False

    @property
    def depth(self) -> int:
        """How many distinct kinds of teaching are present.

        Distinct kinds, not occurrences. This is the single decision that keeps
        volume from masquerading as quality.
        """
        return len(self.kinds)

    @property
    def is_explained(self) -> bool:
        """Whether the material says what the topic is, or why it works."""
        return bool(self.kinds & {SignalKind.DEFINES, SignalKind.EXPLAINS})

    @property
    def is_demonstrated(self) -> bool:
        """Whether the material shows the topic in use."""
        return bool(
            self.kinds
            & {
                SignalKind.EXEMPLIFIES,
                SignalKind.PROCEDURE,
                SignalKind.CONTRASTS,
                SignalKind.ENUMERATES,
            }
        )

    @property
    def is_teachable(self) -> bool:
        """Whether a student could learn the topic from this.

        Requires both halves: knowing what something is without seeing it used
        is not enough, and seeing examples of something never defined is not
        either.
        """
        return self.is_explained and self.is_demonstrated


def _relevant_text(result: SearchResult, terms: list[str]) -> str:
    """The part of a retrieved chunk that is actually about the topic.

    A chunk headed with the topic is about it in full, so the whole text counts:
    a worked example on a slide titled "Multiplication" is teaching
    multiplication whether or not it repeats the word.

    Otherwise only sentences naming the topic count, plus the one immediately
    following each. That adjacency matters because an example almost always
    trails its definition without restating the term - "Multiplication is
    repeated addition. 4 x 3 = 4 + 4 + 4 = 12." - and dropping the second
    sentence would lose exactly the evidence that makes the topic teachable.
    """
    if not terms:
        return ""

    heading = f"{result.heading or ''} {result.heading_path or ''}".lower()
    if any(term in heading for term in terms):
        return result.text

    sentences = [s for s in _SENTENCE.split(result.text) if s.strip()]
    keep: set[int] = set()
    for index, sentence in enumerate(sentences):
        if any(term in sentence.lower() for term in terms):
            keep.add(index)
            if index + 1 < len(sentences):
                keep.add(index + 1)

    return " ".join(sentences[i] for i in sorted(keep))


def is_about(result: SearchResult, terms: list[str]) -> bool:
    """Whether a retrieved chunk names the topic anywhere at all.

    Retrieval ranks by similarity, so a query for Subtraction happily returns
    the page about Addition. That page is not evidence about subtraction, and
    counting it as any is the difference between reporting a topic as missing
    and reporting it as mentioned - which is the difference between telling a
    student their materials do not cover something and implying they do.

    A matching heading counts even when the body is empty, so a slide titled
    with the topic and holding only an unreadable diagram is still about it.
    """
    heading = f"{result.heading or ''} {result.heading_path or ''}".lower()
    if any(term in heading for term in terms):
        return True
    return any(term in result.text.lower() for term in terms)


def relevant_results(topic: str, results: list[SearchResult]) -> list[SearchResult]:
    """The retrieved chunks that actually name the topic."""
    terms = [term for term in query_terms(topic) if len(term) > 2]
    if not terms:
        return list(results)
    return [result for result in results if is_about(result, terms)]


def detect_signals(topic: str, results: list[SearchResult]) -> TeachingSignals:
    """Find the kinds of teaching the retrieved material offers for a topic."""
    terms = [term for term in query_terms(topic) if len(term) > 2]
    signals = TeachingSignals()

    for result in results:
        window = _relevant_text(result, terms)
        if not window.strip():
            # Retrieved on similarity but never names the topic; its teaching
            # belongs to some other subject.
            if result.metadata.get("has_unread_visuals"):
                signals.has_unread_visual = True
            continue

        signals.topic_sentences += len(
            [s for s in _SENTENCE.split(window) if s.strip()]
        )
        signals.materials.add(str(result.material_uuid))
        signals.words_about_topic += len(window.split())

        if _DEFINES.search(window):
            signals.kinds.add(SignalKind.DEFINES)
        if _EXPLAINS.search(window):
            signals.kinds.add(SignalKind.EXPLAINS)
        if _EXEMPLIFIES.search(window) or _WORKED.search(window):
            signals.kinds.add(SignalKind.EXEMPLIFIES)
        if _PROCEDURE.search(window):
            signals.kinds.add(SignalKind.PROCEDURE)
        if _CONTRASTS.search(window):
            signals.kinds.add(SignalKind.CONTRASTS)
        if len(_BULLET.findall(result.text)) >= 3:
            signals.kinds.add(SignalKind.ENUMERATES)

        # A content type can be a teaching signal on its own: a table contrasts,
        # a formula demonstrates, whatever words surround it.
        structural = _STRUCTURAL_SIGNALS.get(result.content_type)
        if structural is not None:
            signals.kinds.add(structural)

        if result.metadata.get("has_unread_visuals"):
            signals.has_unread_visual = True

    return signals
