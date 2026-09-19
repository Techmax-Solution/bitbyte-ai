"""Reading a concept out of source text.

The small, unglamorous layer the tutor's judgements rest on: which sentence in
the uploaded material defines the topic, what parts that definition has, and
whether a student's sentence contains those parts.

It uses no language model, for the same reason the evidence resolver does not.
A rubric produced by a model is a rubric that changes between two students
answering the same question, cannot be shown to anyone who disputes a mark, and
costs a request per interaction. A rubric read out of the lecturer's own
sentence is stable, free, and traceable to the page it came from.

The trade is real and worth naming. This will miss a paraphrase with no shared
vocabulary at all - a student who answers an INNER JOIN question entirely in
set-theory language gets an UNCLEAR rather than a CORRECT. That is the right
way to be wrong here: UNCLEAR asks them to say more, which costs them a
sentence, while a confident wrong mark costs them their trust in the whole
product. A model evaluator can be slotted in later behind the same interface
for exactly this case.

Stemming is deliberately crude. A real stemmer would pull in a dependency and a
language assumption to gain very little: the terms being matched are technical
nouns and verbs from one sentence, where the endings that matter are plural -s
and participle -ing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.retrieval.evidence import _STOPWORDS

# Sentence boundaries. Deliberately simple: source text is already normalised
# by Phase 1, and an abbreviation splitting one sentence in two costs a slightly
# short defining sentence rather than a wrong one.
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")

# The retrieval layer's tokeniser, reproduced rather than reused because this
# module needs to see the words it throws away. Stopwords mark where one idea
# in a definition ends and the next begins - "returns rows / where the / join
# condition matches" - and a tokeniser that has already removed them leaves
# every clause of a sentence looking like one run of words.
_TOKEN = re.compile(r"[a-z0-9_+\-*/=<>^]+")

# Words that carry no topical content. The retrieval layer's list, reused so the
# tutor and the evidence resolver agree on what a content word is, plus the
# connectives that separate clauses.
_EXTRA_STOPWORDS = frozenset(
    """also always any because but each either if into just like may might
    must now often other rather same should since so some
    still such than though thus until very we while whose
    yet all both been being had has have here more most much one two three
    another give given gives take takes use used uses using make makes made"""
    .split()
)

# Words that flip the meaning of a definition rather than decorating it. They
# are kept whatever their length and marked as required, because the single
# most damaging way to mis-mark an answer is to treat "keeps every row even
# when there is no matching row" as the same claim as "keeps matching rows".
# Restricted to negation: quantifiers look similar but do not flip meaning, and
# requiring "both" would mark "it joins two tables" as saying nothing at all.
_NEGATION = frozenset(
    "no not never none without neither nor cannot non unless except".split()
)

# Verbs that mark a sentence as a definition rather than an aside. A sentence
# saying what something "returns" or "means" is the one to teach from; one
# saying it "was covered last week" is not.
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
    """A crude common form for comparing two words.

    Order matters: "matching" must lose "ing" before anything else, and "does"
    must not become "do" only to have the plural rule applied again.

    The trailing "e" is then dropped, and that step is load-bearing rather than
    cosmetic. Without it "reduces" becomes "reduc" while "reduce" stays
    "reduce", so a question asking what something reduces never matches a
    source saying what it reduces - and the same silent failure hits
    "table"/"tables" and every other pair where one side happens to be
    inflected. Dropping it on both sides makes the comparison symmetric, which
    is the only property this function actually needs.
    """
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
    """Whether a token carries topical meaning.

    Any token holding a digit or an operator is kept however short, because
    dropping them by length would empty "1 + 1 = 2" of everything that makes it
    a fact - and arithmetic, formulae and code are exactly the material this
    product handles.
    """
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
    """How far into a sentence the subject first appears.

    A definition leads with its term - "INNER JOIN returns rows where..." -
    while a sentence that mentions it in passing buries it. The position is the
    cheapest usable signal for that difference.
    """
    tokens = [stem(t) for t in _TOKEN.findall(sentence.lower())]
    for index, token in enumerate(tokens):
        if token in subject_stems:
            return index
    return len(tokens)


def defining_sentence(text: str, subject: str, strict: bool = False) -> str:
    """The sentence in this text that best defines the subject.

    `strict` requires the subject's full name to appear. Without it, a partial
    match is accepted, which is right when looking for what a passage says
    about the topic being taught - a paragraph on INNER JOIN may go on to say
    "the join then returns...". It is wrong when looking up a *neighbouring*
    concept to compare against, because "INNER JOIN" and "LEFT JOIN" share the
    word "join", and a loose match there produces a comparison of a definition
    with itself and a misconception report about a confusion nobody had.

    Ranked by how a definition is actually written: it uses a defining verb, it
    names the subject early, and it says enough to be worth quoting. Ranking by
    length alone - the obvious first attempt - reliably picks the wrong
    sentence, because the longest sentence about INNER JOIN is usually the one
    elaborating a consequence rather than the one stating what it is. The
    difference matters more than it looks: this sentence becomes the rubric an
    answer is marked against and the ladder the hints climb.

    The final fallback returns the longest sentence in the passage, because a
    source can teach a concept across a paragraph that never repeats its name
    and no rubric at all is worse than an imperfect one.
    """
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
    """One part of a definition: a run of content words that belong together.

    `terms` are the raw words, `keys` their comparable forms. Both are kept
    because the label shown to a student should read like the source and the
    comparison should not care about plurals.
    """

    label: str
    terms: tuple[str, ...]
    keys: frozenset[str]
    # Negation words in this part. All of them must be present in an answer for
    # it to count, because they are what the part actually asserts.
    required: frozenset[str] = frozenset()
    # A part of more than one word is a substantive clause of the definition -
    # "the join condition matches" - and an answer missing it has missed
    # something. A single word is usually an object the clause acts on, worth
    # crediting when present and too thin to withhold credit over.
    is_essential: bool = True

    def matches(self, answer_keys: set[str]) -> bool:
        """Whether an answer contains this part.

        Any one ordinary term is enough, because a student writing "keeps only
        matching rows" has said the important half of "the join condition
        matches" in their own words, and demanding every word back would mark
        a good answer wrong.

        Negation is the exception and is required outright. An answer that
        drops the "no" has not paraphrased the claim, it has reversed it.
        """
        if self.required and not self.required <= answer_keys:
            return False
        ordinary = self.keys - self.required
        return bool((ordinary or self.keys) & answer_keys)


def concept_parts(
    sentence: str, exclude: str = "", limit: int = 4
) -> list[ConceptPart]:
    """Break a definition into the ideas it is made of.

    Parts are maximal runs of content words, which in practice fall on the
    clause boundaries of a definition: "INNER JOIN returns rows" / "the join
    condition matches" / "both tables". Grouping by run rather than by word
    means a student is told they missed "the matching condition" rather than
    that they missed the word "condition".

    `exclude` removes the subject's own words. Without it, an answer that
    merely repeats the topic name would appear to contain half the definition.
    """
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

    # Longest first: the most substantive part of a definition is the one with
    # the most to say, and it is the one worth telling a student they missed.
    parts.sort(key=lambda p: (-len(p.terms), p.label))
    selected = parts[:limit]

    # A definition made entirely of single words still has to be answerable
    # against, so where nothing qualified as substantive everything counts.
    if selected and not any(p.is_essential for p in selected):
        selected = [
            ConceptPart(p.label, p.terms, p.keys, p.required, is_essential=True)
            for p in selected
        ]
    return selected


def score_against(parts: list[ConceptPart], answer: str) -> tuple[int, int]:
    """How much of a definition an answer contains: matched, and total.

    Used both to mark an answer and to ask the question misconception
    detection turns on - does this answer fit a neighbouring concept better
    than the one being taught?
    """
    if not parts:
        return 0, 0
    answer_keys = stems(answer)
    matched = sum(1 for part in parts if part.matches(answer_keys))
    return matched, len(parts)


def distinctive_keys(parts: list[ConceptPart], against: list[ConceptPart]) -> set[str]:
    """The comparable forms this definition has and another does not.

    Used to tell two neighbouring concepts apart. What INNER JOIN and LEFT JOIN
    share is not evidence of which one a student meant; what only one of them
    says is.
    """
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
    """Whether a response declines to answer rather than answering wrongly.

    Kept separate from a wrong answer because the right response differs. "I
    don't know" earns a hint and nothing else; a wrong answer earns feedback
    about what was wrong with it, and there is nothing to say about an answer
    that was never given.
    """
    return bool(_NON_ANSWERS.match(text or ""))


def slug(text: str) -> str:
    """A stable identifier fragment for a concept name."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


# --- turning a statement into a question ------------------------------------------

# Sentence shapes a question can be built from. Each maps a subject-verb-object
# sentence to an interrogative that asks for the object without containing it.
#
# These live here rather than beside either caller because two phases build
# questions from source sentences - flashcards and assessment - and a second
# copy of the patterns would drift from the first the moment either was tuned.
#
# The head-noun variant matters: "What rows does an INNER JOIN return?" reads
# like a question a person would ask, where "What does INNER JOIN return?" reads
# like a template. Both are honest; the first is better, and it is available
# whenever the object starts with a noun.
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
    """Whether the material actually discusses a named concept.

    A multi-word concept has to appear as a phrase. Checking its words
    separately says RIGHT JOIN is covered by a page that happens to mention
    "the right table" and "an inner join" - which is how a summary ends up
    listing a topic the student's course never taught, and how a question about
    one concept ends up sourced to a page about its neighbour.
    """
    normalised = " ".join(corpus.lower().split())
    words = concept.strip().split()
    if len(words) > 1:
        return " ".join(concept.lower().split()) in normalised
    return bool(stems(concept) & stems(corpus))


def split_predicate(sentence: str, subject: str) -> tuple[str, str, str] | None:
    """Break a sentence into subject, verb template and object.

    Returns None when no recognised predicate is present, which is the common
    case for prose that narrates rather than states. Declining to build a
    question from a sentence is the correct outcome far more often than not.
    """
    subject_keys = stems(subject)
    for pattern, template, _verb in PREDICATES:
        match = re.search(pattern, sentence, re.IGNORECASE)
        if match is None:
            continue
        before = sentence[: match.start()].strip()
        after = sentence[match.end() :].strip()
        if not after or len(after.split()) < 2:
            continue
        # The subject must be what the sentence is about, and the *whole* name
        # of it. A partial match accepts "A LEFT JOIN keeps every row..." as a
        # sentence about INNER JOIN, because the two share the word "join", and
        # what comes out attributes one concept's behaviour to the other.
        if subject_keys and not (subject_keys <= stems(before)):
            continue
        if len(before.split()) > 12:
            continue
        return before or subject, template, after
    return None


def similarity(left: set[str], right: set[str]) -> float:
    """Jaccard overlap of two term sets.

    Chosen over an embedding comparison because it needs no provider, is
    reproducible, and is adequate for what it detects: two questions about the
    same sentence share most of their content words. Shared by the flashcard
    and assessment duplicate checks.
    """
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)
