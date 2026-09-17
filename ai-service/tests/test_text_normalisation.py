"""Unicode normalisation tests.

Found while extracting a real CV. The extraction itself was correct, but the
surrounding handling of unusual characters was not, and the failures are silent:
nothing errors, the text just stops matching itself.
"""

from app.documents.pipeline import content_hash
from app.extraction.pdf import _normalise


class TestHashStability:
    """Identical-looking text must hash identically.

    Otherwise duplicate upload detection misses re-uploads of the same file
    exported by a different tool.
    """

    def test_composed_and_decomposed_forms_hash_the_same(self) -> None:
        # Word and PDF exporters disagree about whether an accented letter is
        # one codepoint or a letter plus a combining mark.
        composed = "Na\u00efve Bayes"
        decomposed = "Nai\u0308ve Bayes"

        assert content_hash(_normalise(composed)) == content_hash(
            _normalise(decomposed)
        )

    def test_ligature_and_plain_spelling_hash_the_same(self) -> None:
        assert content_hash(_normalise("classi\ufb01cation")) == content_hash(
            _normalise("classification")
        )

    def test_nbsp_and_plain_space_hash_the_same(self) -> None:
        assert content_hash(_normalise("inner\u00a0join")) == content_hash(
            _normalise("inner join")
        )


class TestInvisibleCharacters:
    """Characters that render as nothing but break exact matching."""

    def test_zero_width_space_is_removed(self) -> None:
        # Renders as "innerjoin" but would never match a search for it.
        assert _normalise("inner\u200bjoin") == "innerjoin"

    def test_byte_order_mark_is_removed(self) -> None:
        assert _normalise("\ufeffInner join") == "Inner join"

    def test_soft_hyphen_is_removed(self) -> None:
        assert _normalise("inner\u00adjoin") == "innerjoin"

    def test_zero_width_joiners_are_removed(self) -> None:
        assert _normalise("a\u200cb\u200dc") == "abc"


class TestMeaningfulCharactersSurvive:
    """Normalisation must not strip punctuation that carries meaning."""

    def test_en_dash_survives(self) -> None:
        assert "\u2013" in _normalise("Developer \u2013 Associate")

    def test_em_dash_survives(self) -> None:
        assert "\u2014" in _normalise("a query \u2014 cheaply")

    def test_curly_quotes_survive(self) -> None:
        assert _normalise("\u201crewrites\u201d") == "\u201crewrites\u201d"

    def test_bullets_survive(self) -> None:
        assert _normalise("\u2022 item") == "\u2022 item"

    def test_accented_letters_survive(self) -> None:
        assert "\u00e9" in _normalise("caf\u00e9")

    def test_non_latin_scripts_survive(self) -> None:
        # Course material is not always English.
        assert _normalise("\u4f60\u597d") == "\u4f60\u597d"

    def test_mathematical_symbols_survive(self) -> None:
        assert _normalise("x \u2264 y \u2260 z") == "x \u2264 y \u2260 z"


class TestAllFormatsNormaliseIdentically:
    """The same sentence must hash the same whichever format it arrived in."""

    def test_pptx_clean_matches_pdf_normalise(self) -> None:
        from app.extraction.pptx import _clean as pptx_clean

        text = "Na\u00efve\u200b Bayes classi\ufb01cation"
        assert content_hash(pptx_clean(text)) == content_hash(_normalise(text))
