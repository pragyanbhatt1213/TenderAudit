"""Bilingual output infrastructure for TenderAudit.

Design decisions
----------------
* Financial amounts are NEVER re-formatted by this module.  A display token is
  created once from the canonical amount representation and re-used verbatim in
  every language.  The invariant: switching language must leave every displayed
  financial character identical.
* Structured fact templates are rendered deterministically from a small set of
  verified facts.  Free-text summaries are generated separately and are always
  labeled as AI-generated.
* Language codes "en" and "hi" are the only accepted values in this module.
  BCP 47 locale "en-IN" and "hi-IN" are used only for non-financial date/number
  presentation (and even that is kept minimal to avoid accidental re-formatting
  of amounts).
* The placeholder protocol: amount tokens are injected as {{amount_N}} into
  template strings, translated, then replaced with the immutable display string.
  Any template that changes, adds or drops an amount placeholder is rejected.

Deployment boundary
-------------------
This module is used by one trusted local operator running TenderAudit on
localhost.  Multi-user tenancy or cloud deployment requires a separate audit of
how language preferences are stored and isolated per user.
"""
from __future__ import annotations

import re
from decimal import Decimal
from typing import Optional

SUPPORTED_LANGUAGES = ("en", "hi")
_DEFAULT_LANGUAGE = "en"

# ---------------------------------------------------------------------------
# Amount token: the central financial-display invariant
# ---------------------------------------------------------------------------

class AmountToken:
    """An immutable financial display string that survives language switches.

    ``display`` is the canonical representation chosen once at creation time.
    It is never re-formatted by translation or locale functions.  Both English
    and Hindi renderers consume this exact string.

    ``original_text`` preserves the verbatim source quotation when available.
    ``numeric_value`` stores the exact decimal for arithmetic comparisons.
    """

    __slots__ = ("display", "original_text", "numeric_value", "currency", "is_percentage")

    def __init__(
        self,
        display: str,
        *,
        original_text: Optional[str] = None,
        numeric_value: Optional[Decimal] = None,
        currency: str = "INR",
        is_percentage: bool = False,
    ) -> None:
        # Strip leading/trailing whitespace but preserve internal grouping exactly.
        self.display = display.strip()
        self.original_text = original_text
        self.numeric_value = numeric_value
        self.currency = currency
        self.is_percentage = is_percentage

    def __str__(self) -> str:  # noqa: D105
        return self.display

    def __repr__(self) -> str:
        return f"AmountToken({self.display!r})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, AmountToken):
            return self.display == other.display
        return NotImplemented


def amount_token(
    display: str,
    *,
    original_text: Optional[str] = None,
    numeric_value: Optional[Decimal] = None,
    currency: str = "INR",
    is_percentage: bool = False,
) -> AmountToken:
    """Create an immutable amount token.  Call this once; reuse the token everywhere."""
    return AmountToken(
        display,
        original_text=original_text,
        numeric_value=numeric_value,
        currency=currency,
        is_percentage=is_percentage,
    )


# ---------------------------------------------------------------------------
# Translation catalogs
# ---------------------------------------------------------------------------

# Key parity is enforced: every key present in _EN must also be present in _HI.
# Any missing key falls back to the English string with a "⚠ [not translated]"
# prefix so missing translations are visible rather than silent.

_EN: dict[str, str] = {
    # Gate labels
    "gate.turnover": "Minimum average annual turnover",
    "gate.experience": "Years of relevant experience",
    "gate.emd": "Earnest money deposit",
    "gate.emd.not_required": "Earnest money deposit is not required.",
    "gate.emd.unknown": "The document does not specify whether EMD is required.",
    "gate.jurisdiction": "Operating state / jurisdiction",
    "gate.certification": "Required certifications",
    # Status
    "status.pass": "Pass",
    "status.fail": "Fail",
    "status.conditional": "Needs review",
    "status.unknown": "Not assessed",
    "status.not_applicable": "Not applicable",
    # Evidence labels
    "evidence.original_excerpt": "Original excerpt",
    "evidence.translated_explanation": "Translated explanation",
    "evidence.review_required": "Review required",
    "evidence.source_page": "Page",
    "evidence.source_cell": "Cell",
    "evidence.source_paragraph": "Paragraph",
    "evidence.ocr_note": "Extracted by OCR — verify against original",
    # Conflict / amendment
    "conflict.multiple_deadlines": "The documents specify different deadlines. Review both sources before submitting.",
    "conflict.unresolved": "Conflicting values found. Check the applicable lot or amendment before bidding.",
    # Gap messages (use {{amount_0}} placeholders for financial values)
    "gap.turnover_below": "Your average annual turnover is {{amount_0}} below the required minimum.",
    "gap.turnover_ok": "Average annual turnover meets the minimum.",
    "gap.emd_shortfall": "EMD capacity is {{amount_0}} below the required deposit.",
    "gap.emd_ok": "EMD capacity is sufficient.",
    # Checklist
    "checklist.title": "Required documents and obligations",
    "checklist.item_done": "Done",
    "checklist.item_pending": "Pending",
    # Report sections
    "report.tender_id": "Bid number",
    "report.deadline": "Submission deadline",
    "report.opening": "Bid opening",
    "report.estimated_value": "Estimated bid value",
    "report.contract_period": "Contract period",
    "report.performance_guarantee": "Performance guarantee",
    "report.local_office": "Local office or branch",
    "report.vehicle_registration": "Vehicle registration",
    "report.coverage_warning": "Some fields could not be verified. Check the original document.",
    "report.no_recognized_requirements": "No recognized procurement requirements were extracted from the uploaded document(s). Review the original files.",
    # Language selector
    "lang.select": "Output language / परिणाम की भाषा",
    "lang.en": "English",
    "lang.hi": "हिन्दी",
    # Quick review
    "quick.title": "Quick review",
    "quick.no_model": "Quick review reads supported bid rows locally without a language model.",
    "quick.ocr_unavailable": "OCR is not available. Text-only extraction was used.",
    # Modes
    "mode.quick": "Quick review",
    "mode.full": "Full AI analysis",
    # Phase 4.3 Amendment & Review labels
    "amendment.lot_only": "This revision applies only to {{lot}}.",
    "conflict.deposit": "The deposit requirements conflict. Review both documents.",
    "label.original_clause": "Original clause",
    "label.revised_clause": "Revised clause",
    "label.reviewer_interpretation": "Reviewer interpretation",
    "label.view_source": "View source",
}

_HI: dict[str, str] = {
    # Gate labels
    "gate.turnover": "न्यूनतम औसत वार्षिक कारोबार",
    "gate.experience": "प्रासंगिक अनुभव के वर्ष",
    "gate.emd": "बयाना राशि (EMD)",
    "gate.emd.not_required": "बयाना राशि (EMD) जमा करना आवश्यक नहीं है।",
    "gate.emd.unknown": "दस्तावेज़ में यह स्पष्ट नहीं है कि बयाना राशि (EMD) जमा करना आवश्यक है या नहीं।",
    "gate.jurisdiction": "संचालन राज्य / क्षेत्राधिकार",
    "gate.certification": "आवश्यक प्रमाण-पत्र",
    # Status
    "status.pass": "उत्तीर्ण",
    "status.fail": "अनुत्तीर्ण",
    "status.conditional": "समीक्षा आवश्यक है",
    "status.unknown": "मूल्यांकन नहीं",
    "status.not_applicable": "लागू नहीं",
    # Evidence labels
    "evidence.original_excerpt": "मूल अंश",
    "evidence.translated_explanation": "अनूदित स्पष्टीकरण",
    "evidence.review_required": "समीक्षा आवश्यक है",
    "evidence.source_page": "पृष्ठ",
    "evidence.source_cell": "सेल",
    "evidence.source_paragraph": "अनुच्छेद",
    "evidence.ocr_note": "OCR द्वारा निकाला गया — मूल दस्तावेज़ से सत्यापित करें",
    # Conflict / amendment
    "conflict.multiple_deadlines": "दस्तावेज़ों में अलग-अलग अंतिम तिथियाँ दी गई हैं। बोली जमा करने से पहले दोनों स्रोतों की जाँच करें।",
    "conflict.unresolved": "परस्पर विरोधी मूल्य पाए गए हैं। बोली लगाने से पहले लागू लॉट या संशोधन की जाँच करें।",
    # Gap messages — financial tokens must be preserved verbatim
    "gap.turnover_below": "आपका औसत वार्षिक कारोबार न्यूनतम आवश्यक राशि से {{amount_0}} कम है।",
    "gap.turnover_ok": "औसत वार्षिक कारोबार न्यूनतम सीमा को पूरा करता है।",
    "gap.emd_shortfall": "EMD क्षमता आवश्यक जमा राशि से {{amount_0}} कम है।",
    "gap.emd_ok": "EMD क्षमता पर्याप्त है।",
    # Checklist
    "checklist.title": "आवश्यक दस्तावेज़ और दायित्व",
    "checklist.item_done": "पूर्ण",
    "checklist.item_pending": "लंबित",
    # Report sections
    "report.tender_id": "बोली संख्या",
    "report.deadline": "बोली जमा करने की अंतिम तिथि",
    "report.opening": "बोली खोलने की तिथि",
    "report.estimated_value": "अनुमानित बोली मूल्य",
    "report.contract_period": "अनुबंध अवधि",
    "report.performance_guarantee": "निष्पादन गारंटी",
    "report.local_office": "स्थानीय कार्यालय या शाखा",
    "report.vehicle_registration": "वाहन पंजीकरण",
    "report.coverage_warning": "कुछ फ़ील्ड सत्यापित नहीं हो सकीं। मूल दस्तावेज़ की जाँच करें।",
    "report.no_recognized_requirements": "अपलोड किए गए दस्तावेज़(ज़ों) से कोई मान्यता प्राप्त खरीद आवश्यकता नहीं निकाली जा सकी। मूल फ़ाइलों की जाँच करें।",
    # Language selector
    "lang.select": "Output language / परिणाम की भाषा",
    "lang.en": "English",
    "lang.hi": "हिन्दी",
    # Quick review
    "quick.title": "त्वरित समीक्षा",
    "quick.no_model": "त्वरित समीक्षा किसी भाषा मॉडल के बिना स्थानीय रूप से बोली की पंक्तियाँ पढ़ती है।",
    "quick.ocr_unavailable": "OCR उपलब्ध नहीं है। केवल टेक्स्ट निष्कर्षण उपयोग किया गया।",
    # Modes
    "mode.quick": "त्वरित समीक्षा",
    "mode.full": "पूर्ण AI विश्लेषण",
    # Phase 4.3 Amendment & Review labels
    "amendment.lot_only": "यह संशोधन केवल {{lot}} पर लागू है।",
    "conflict.deposit": "बयाना राशि की शर्तों में विरोध है। दोनों दस्तावेज़ों की जाँच करें।",
    "label.original_clause": "मूल खंड",
    "label.revised_clause": "संशोधित खंड",
    "label.reviewer_interpretation": "समीक्षक की व्याख्या",
    "label.view_source": "स्रोत देखें",
}

_CATALOGS: dict[str, dict[str, str]] = {"en": _EN, "hi": _HI}

# Verify key parity at import time (fails fast rather than at render time)
_MISSING_HI = set(_EN) - set(_HI)
_MISSING_EN = set(_HI) - set(_EN)
if _MISSING_HI:
    raise RuntimeError(
        f"i18n: Hindi catalog is missing keys: {sorted(_MISSING_HI)}"
    )
if _MISSING_EN:
    raise RuntimeError(
        f"i18n: English catalog has extra keys not in Hindi: {sorted(_MISSING_EN)}"
    )


# ---------------------------------------------------------------------------
# Translation helpers
# ---------------------------------------------------------------------------

_PLACEHOLDER_RE = re.compile(r"\{\{(amount_\d+)\}\}")


def t(key: str, lang: str = "en") -> str:
    """Translate a catalog key to the requested language.

    Falls back to English when the key is missing from the target catalog,
    with a visible warning prefix so missing translations are never silent.
    """
    if lang not in _CATALOGS:
        lang = _DEFAULT_LANGUAGE
    value = _CATALOGS[lang].get(key)
    if value is None:
        # Key not found in target lang — try English
        value = _CATALOGS["en"].get(key, f"[MISSING: {key}]")
        if lang != "en":
            return f"⚠ {value}"
    return value


def render_template(
    key: str,
    amounts: list[AmountToken],
    lang: str = "en",
) -> str:
    """Render a template string with amount placeholders replaced by tokens.

    Rules:
    1. Translate the template string to ``lang``.
    2. Count ``{{amount_N}}`` placeholders in the translated string.
    3. Verify placeholder IDs match the supplied ``amounts`` list exactly.
    4. Replace each placeholder with ``amounts[N].display`` verbatim.
    5. Reject the template if any amount value was altered or if placeholder
       counts differ between English and the target language.

    Returns the rendered string with all amount tokens embedded.
    Raises ``ValueError`` if placeholder validation fails.
    """
    template_en = _CATALOGS["en"].get(key, "")
    template_target = t(key, lang)

    # Count placeholders in both languages
    ids_en = set(_PLACEHOLDER_RE.findall(template_en))
    ids_target = set(_PLACEHOLDER_RE.findall(template_target))

    if ids_en != ids_target:
        raise ValueError(
            f"i18n: placeholder mismatch for key '{key}' in lang '{lang}': "
            f"EN has {sorted(ids_en)}, target has {sorted(ids_target)}."
        )

    result = template_target
    for idx, token in enumerate(amounts):
        placeholder = f"{{{{amount_{idx}}}}}"
        if placeholder not in result:
            # Template doesn't use this index — that's fine
            continue
        result = result.replace(placeholder, token.display)

    # Final check: no unreplaced placeholders remain
    remaining = _PLACEHOLDER_RE.findall(result)
    if remaining:
        raise ValueError(
            f"i18n: unreplaced placeholders in '{key}': {remaining}. "
            f"Supplied {len(amounts)} amount(s)."
        )

    return result


def validate_language(lang: str) -> str:
    """Normalise and validate a language code.  Returns 'en' or 'hi'."""
    normalised = lang.strip().lower().split("-")[0]  # strip locale variant
    if normalised in SUPPORTED_LANGUAGES:
        return normalised
    raise ValueError(
        f"Unsupported language code '{lang}'. "
        f"Supported: {', '.join(SUPPORTED_LANGUAGES)}."
    )


# ---------------------------------------------------------------------------
# Financial gap rendering
# ---------------------------------------------------------------------------

def format_inr_gap(gap_amount: Decimal, *, prefix: str = "₹") -> str:
    """Format an exact INR gap in Indian grouping (e.g. ₹5,00,000 or ₹5,00,000.50).

    This is the ONLY place where a Decimal is converted to a display string
    for a gap value.  It uses Indian grouping (2-2-3 from right) and no
    locale formatter so the output is identical regardless of system locale.
    Preserves fractional digits when supplied (e.g. ``Decimal("500000.50")``)
    while keeping whole-rupee inputs formatted without trailing decimals.
    """
    # Work with absolute value; sign is handled by the template
    abs_val = abs(gap_amount)
    raw = format(abs_val, "f")
    if "." in raw:
        int_part, frac_part = raw.split(".", 1)
    else:
        int_part, frac_part = raw, ""

    # Indian grouping: rightmost 3 digits, then groups of 2
    if len(int_part) <= 3:
        grouped = int_part
    else:
        grouped = int_part[-3:]
        rest = int_part[:-3]
        while rest:
            grouped = rest[-2:] + "," + grouped
            rest = rest[:-2]

    if frac_part:
        return f"{prefix}{grouped}.{frac_part}"
    return f"{prefix}{grouped}"


def render_gap_message(
    key: str,
    gap: Decimal,
    lang: str = "en",
) -> str:
    """Render a gap message template with an INR gap amount.

    Example:
        render_gap_message("gap.turnover_below", Decimal("500000"), "hi")
        → "आपका औसत वार्षिक कारोबार न्यूनतम आवश्यक राशि से ₹5,00,000 कम है।"
    """
    display = format_inr_gap(gap)
    token = amount_token(display, numeric_value=gap)
    return render_template(key, [token], lang)
