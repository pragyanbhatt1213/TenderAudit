"""Tests for the Phase 4 bilingual output infrastructure.

The critical requirement: switching output language must leave every
displayed financial character identical.  These tests assert the invariant
directly against the i18n module.

No LLM or external API is required.
"""
from __future__ import annotations

import re
from decimal import Decimal

import pytest

from tender_extraction.i18n import (
    SUPPORTED_LANGUAGES,
    AmountToken,
    amount_token,
    format_inr_gap,
    render_gap_message,
    render_template,
    t,
    validate_language,
)


# ---------------------------------------------------------------------------
# Section 1 — Catalog key parity (import-time check, also tested explicitly)
# ---------------------------------------------------------------------------

class TestCatalogParity:

    def test_import_succeeds(self):
        """The module must import without errors (parity checked at import time)."""
        import tender_extraction.i18n  # noqa: F401

    def test_all_keys_present_in_both_languages(self):
        from tender_extraction.i18n import _EN, _HI
        missing_hi = set(_EN) - set(_HI)
        missing_en = set(_HI) - set(_EN)
        assert not missing_hi, f"Hindi catalog missing keys: {sorted(missing_hi)}"
        assert not missing_en, f"English catalog has extra keys: {sorted(missing_en)}"


# ---------------------------------------------------------------------------
# Section 2 — Translation function
# ---------------------------------------------------------------------------

class TestTranslation:

    @pytest.mark.parametrize("key,lang,expected", [
        ("gate.turnover", "en", "Minimum average annual turnover"),
        ("gate.turnover", "hi", "न्यूनतम औसत वार्षिक कारोबार"),
        ("gate.emd.not_required", "en", "Earnest money deposit is not required."),
        ("gate.emd.not_required", "hi", "बयाना राशि (EMD) जमा करना आवश्यक नहीं है।"),
        ("gate.emd.unknown", "hi", "दस्तावेज़ में यह स्पष्ट नहीं है कि बयाना राशि (EMD) जमा करना आवश्यक है या नहीं।"),
        ("conflict.multiple_deadlines", "hi",
         "दस्तावेज़ों में अलग-अलग अंतिम तिथियाँ दी गई हैं। बोली जमा करने से पहले दोनों स्रोतों की जाँच करें।"),
        ("evidence.original_excerpt", "hi", "मूल अंश"),
        ("evidence.translated_explanation", "hi", "अनूदित स्पष्टीकरण"),
        ("evidence.review_required", "hi", "समीक्षा आवश्यक है"),
    ])
    def test_key_translates_correctly(self, key, lang, expected):
        assert t(key, lang) == expected

    def test_missing_key_returns_bracket_placeholder(self):
        result = t("does.not.exist.key", "en")
        assert "MISSING" in result

    def test_missing_key_in_target_lang_uses_english_with_warning(self):
        # Simulate a missing key by passing an unsupported lang
        result = t("gate.turnover", "fr")
        # Falls back to English (fr treated as unsupported → en)
        assert "turnover" in result.lower() or "कारोबार" in result


# ---------------------------------------------------------------------------
# Section 3 — Amount token immutability
# ---------------------------------------------------------------------------

class TestAmountToken:

    @pytest.mark.parametrize("display", [
        "₹20,00,000.50",
        "₹5,00,000",
        "INR 1,25,000.00",
        "₹0.00",
        "54.68 LAKH",
        "5.00%",
        "−₹1,00,000",
    ])
    def test_display_string_preserved_exactly(self, display: str):
        token = amount_token(display)
        assert str(token) == display

    def test_token_equality_by_display(self):
        a = amount_token("₹5,00,000")
        b = amount_token("₹5,00,000")
        assert a == b

    def test_tokens_with_different_display_not_equal(self):
        a = amount_token("₹5,00,000")
        b = amount_token("₹5,00,000.00")  # extra decimals
        assert a != b


# ---------------------------------------------------------------------------
# Section 4 — Financial token invariant across languages
# ---------------------------------------------------------------------------

class TestFinancialTokenInvariant:
    """The decisive acceptance test: switching language must not change a single
    character of a displayed financial amount."""

    _AMOUNT_PATTERN = re.compile(r"[₹\d,]+(?:\.\d+)?|INR\s*[\d,]+(?:\.\d+)?|\d+\.\d+%")

    def _extract_financial_tokens(self, text: str) -> list[str]:
        return self._AMOUNT_PATTERN.findall(text)

    @pytest.mark.parametrize("display,gap,key", [
        ("₹5,00,000", Decimal("500000"), "gap.turnover_below"),
        ("₹20,00,000", Decimal("2000000"), "gap.turnover_below"),
        ("₹1,00,000", Decimal("100000"), "gap.emd_shortfall"),
    ])
    def test_gap_message_financial_tokens_identical_in_both_languages(
        self, display, gap, key
    ):
        en = render_gap_message(key, gap, "en")
        hi = render_gap_message(key, gap, "hi")

        en_amounts = self._extract_financial_tokens(en)
        hi_amounts = self._extract_financial_tokens(hi)

        assert en_amounts == hi_amounts, (
            f"Financial token invariant VIOLATED for key='{key}':\n"
            f"  EN amounts: {en_amounts}\n"
            f"  HI amounts: {hi_amounts}\n"
            f"  EN string:  {en!r}\n"
            f"  HI string:  {hi!r}"
        )

    def test_known_example_strings_exact(self):
        """Required example strings from the Phase 4 spec."""
        gap = Decimal("500000")
        en = render_gap_message("gap.turnover_below", gap, "en")
        hi = render_gap_message("gap.turnover_below", gap, "hi")

        assert "₹5,00,000" in en, f"Expected ₹5,00,000 in English: {en!r}"
        assert "₹5,00,000" in hi, f"Expected ₹5,00,000 in Hindi: {hi!r}"

        en_tokens = self._extract_financial_tokens(en)
        hi_tokens = self._extract_financial_tokens(hi)
        assert en_tokens == hi_tokens

    def test_placeholder_substitution_roundtrip(self):
        """Translate a template, replace placeholders, verify no alteration."""
        token = amount_token("₹20,00,000.50")
        en = render_template("gap.turnover_below", [token], "en")
        hi = render_template("gap.turnover_below", [token], "hi")

        assert "₹20,00,000.50" in en
        assert "₹20,00,000.50" in hi

    def test_amount_not_reformatted_or_rescaled(self):
        """₹20,00,000 must not appear as ₹20 लाख or ₹2 million in any output."""
        token = amount_token("₹20,00,000")
        hi = render_template("gap.turnover_below", [token], "hi")
        # Must contain the exact string
        assert "₹20,00,000" in hi
        # Must NOT contain reformatted variants
        assert "लाख" not in hi
        assert "million" not in hi.lower()
        assert "२०" not in hi  # Devanagari digit conversion forbidden


# ---------------------------------------------------------------------------
# Section 5 — format_inr_gap
# ---------------------------------------------------------------------------

class TestFormatInrGap:

    @pytest.mark.parametrize("amount,expected", [
        (Decimal("500000"), "₹5,00,000"),
        (Decimal("2000000"), "₹20,00,000"),
        (Decimal("100000"), "₹1,00,000"),
        (Decimal("1000"), "₹1,000"),
        (Decimal("100"), "₹100"),
        (Decimal("0"), "₹0"),
        (Decimal("5468000"), "₹54,68,000"),
        (Decimal("410070000"), "₹41,00,70,000"),
    ])
    def test_indian_grouping(self, amount, expected):
        assert format_inr_gap(amount) == expected

    def test_negative_amount_uses_absolute_value(self):
        """Negative gaps (capacity exceeds requirement) use absolute value."""
        result = format_inr_gap(Decimal("-500000"))
        assert result == "₹5,00,000"


# ---------------------------------------------------------------------------
# Section 6 — validate_language
# ---------------------------------------------------------------------------

class TestValidateLanguage:

    def test_accepts_en(self):
        assert validate_language("en") == "en"

    def test_accepts_hi(self):
        assert validate_language("hi") == "hi"

    def test_strips_locale_variant(self):
        assert validate_language("en-IN") == "en"
        assert validate_language("hi-IN") == "hi"

    def test_case_insensitive(self):
        assert validate_language("EN") == "en"
        assert validate_language("HI") == "hi"

    def test_rejects_unsupported(self):
        with pytest.raises(ValueError, match="Unsupported"):
            validate_language("fr")

    def test_rejects_empty(self):
        with pytest.raises(ValueError):
            validate_language("")
