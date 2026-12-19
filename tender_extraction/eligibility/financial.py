"""Financial amount interpretation and turnover basis classification."""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Optional

from tender_extraction.normalization import parse_inr_amount

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

_AMOUNT_TOKEN = re.compile(
    r"(?:₹|Rs\.?|INR|रु[०0.]?|रू[०0.]?|रूपये|रुपये)?\s*"
    r"([\d,]+(?:\.\d+)?)\s*(lakhs?|lacs?|crores?|करोड़|करोड|लाख|हजार|thousand)?",
    re.I,
)
_FINANCIAL_YEAR = re.compile(r"\b(20\d{2})\s*[-–]\s*(\d{2,4})\b")

_EACH_YEAR = re.compile(
    r"(?i)in\s+each\s+(?:of\s+the\s+last\s+)?(?:(?:\d+|three|five|two)\s+)?(?:financial\s+)?years?"
    r"|प्रतिवर्ष|प्रत्येक\s+वर्ष|हर\s+वर्ष",
)
_ANY_ONE_YEAR = re.compile(r"(?i)any\s+one\s+(?:financial\s+)?year|किसी\s+एक\s+वर्ष")
_AGGREGATE = re.compile(r"(?i)aggregate|cumulative|total\s+turnover|कुल")
_AVERAGE = re.compile(r"(?i)average\s+annual|औसत\s+वार्षिक|औसत")
_OEM = re.compile(r"(?i)\bOEM\b|manufacturer|निर्माता")


def to_inr(raw: Optional[str]) -> Optional[int]:
    """Parse any supported amount spelling to exact integer rupees.

    Handles ₹/Rs./INR prefixes, Indian and western grouping, lakh/crore scale
    words in English and Devanagari, and Devanagari digits.  Uses the shared
    Decimal-based parser; never performs floating-point arithmetic.
    """
    if raw is None:
        return None
    text = str(raw).translate(_DEVANAGARI_DIGITS)
    token = _AMOUNT_TOKEN.fullmatch(text.strip().removesuffix("/-").strip())
    if not token:
        return parse_inr_amount(text)
    number, scale = token.group(1), (token.group(2) or "").strip()
    candidate = number
    if scale:
        candidate = f"{number} {scale}"
    return parse_inr_amount(candidate)


def amount_exact(raw: Optional[str]) -> Optional[str]:
    """Return the exact decimal string for an amount, preserving precision."""
    value = to_inr(raw)
    if value is None:
        return None
    return str(value)


def classify_turnover(label_text: str, clause_text: str = "") -> dict:
    """Classify a turnover requirement by subject, basis and value window.

    Basis values: average_annual | each_year | any_one_year | aggregate.
    Subject values: bidder | oem.
    """
    combined = f"{label_text} {clause_text}"
    subject = "oem" if _OEM.search(combined) else "bidder"
    if _EACH_YEAR.search(combined):
        basis = "each_year"
    elif _ANY_ONE_YEAR.search(combined):
        basis = "any_one_year"
    elif _AGGREGATE.search(combined):
        basis = "aggregate"
    elif _AVERAGE.search(combined):
        basis = "average_annual"
    else:
        basis = "annual"
    return {"subject": subject, "turnover_basis": basis}


def financial_years(clause_text: str) -> list[str]:
    """Extract explicit financial-year spans (e.g. 2023-24) without guessing."""
    years: list[str] = []
    for match in _FINANCIAL_YEAR.finditer(clause_text or ""):
        years.append(f"{match.group(1)}-{match.group(2)}")
    return years


def pct_to_inr(base_inr: Optional[int], pct: Decimal | str | int | float) -> Optional[int]:
    """Derive an INR value from a percentage of an explicit base.

    Uses Decimal ROUND_HALF_UP like the existing table-derivation policy.
    Returns None when the base is unavailable rather than guessing.
    """
    if base_inr is None:
        return None
    try:
        base = Decimal(str(base_inr))
        rate = Decimal(str(pct))
    except (InvalidOperation, ValueError):
        return None
    from decimal import ROUND_HALF_UP
    return int((base * rate / Decimal(100)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


_TURNOVER = re.compile(
    r"(?:(?:bidder|OEM|manufacturer)(?:'s)?\s+)?(?:minimum\s+)?"
    r"(?:(?:average|aggregate|cumulative|annual|financial)\s+){0,3}"
    r"turnover(?:\s+of\s+(?:the\s+)?(?:bidder|OEM|manufacturer))?"
    r"(?:\s*\(For (?:the last )?\d+ (?:Financial )?Years?\))?"
    r"(?:\s+(?:of|shall be|should be|not less than|at least))*"
    r"|(?:प्रतिवर्ष|प्रत्येक वर्ष|औसत)\s+(?:न्यूनतम\s+)?टर्न\s*ओवर", re.I)
_AMOUNT = re.compile(
    r"[\s:–-]*(?:रैं|हैं|रू[०0]?|₹|Rs\.?|INR)?\s*"
    r"(\d[\d,]*(?:\.\d+)?(?:\s*(?:lakhs?|lacs?|crores?|लाख|करोड़))?)(?![\d,.]|\s*%)", re.I)


def turnover_rows(clauses, document_id):
    from .conditions import build_requirement
    for c in clauses:
        raw = c["text"]
        for m in _TURNOVER.finditer(raw):
            amount = _AMOUNT.match(raw, m.end())
            if not amount:
                continue
            value = amount_exact(amount[1])
            if value is None:
                continue
            tail = re.match(r"\s+(?:in )?(?:each|any one|during|for the last)\b[^.;\n]{0,70}",
                            raw[amount.end():], re.I)
            excerpt = raw[m.start():amount.end()+(tail.end() if tail else 0)]
            attrs = classify_turnover(" ".join(excerpt.split()))
            window = re.search(r"(\d+|three|five|two)\s+(?:financial\s+)?years?", excerpt, re.I)
            duration = None
            if window:
                word = window[1].lower()
                duration = int(word) if word.isdigit() else {"three":3, "five":5, "two":2}[word]
            years = financial_years(raw[max(0,m.start()-90):m.start()]) if "टर्न" in excerpt else []
            if years:
                excerpt = raw[max(0,m.start()-90):amount.end()]
            yield build_requirement(category="turnover_basis", document_id=document_id, page=c["page"],
                exact_text=excerpt, index=f"{c['clause_index']}-{m.start()}", operator="SINGLE",
                amount_exact=value, financial_years=years, lookback_years=duration or len(years) or None, **attrs)


def amount_disagreements(text):
    # Hindi scans often render the rupee sign as Go/wo and lose a decimal.
    # Strip the currency glyph before parsing either side independently.
    currency = r"(?:₹|INR|Rs\.?|र[ुू][०0.]?|Go|wo)"
    pattern = (rf"{currency}\s*([\d,]+(?:\.\d+)?(?:\s*(?:lakh|crore|लाख|करोड़))?)"
               rf"\s*(?:/-)?\s*\(\s*(?:{currency}\s*)?([^()\d\n]{{3,70}})\)")
    for match in re.finditer(pattern, text, re.I):
        a, b = to_inr(match[1]), to_inr(match[2])
        if a is not None and b is not None and a != b:
            yield match[0]
