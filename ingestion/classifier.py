"""Deterministic document-role classifier for TenderAudit.

Classifies a document into one of these roles using only text signals and
structure — no language model is involved.  This makes it usable offline in
Quick review mode.

Roles
-----
  main_bid          Primary bid/NIT document with its own tender ID.
  terms             General conditions, staff-car rules, annexures without a
                    separate tender ID.
  technical_spec    Technical specification sheet, annexure with spec tables.
  financial_boq     Bill of Quantities, Schedule of Requirements, price schedule.
  eligibility       Standalone eligibility/criteria document.
  amendment         Corrigendum, addendum, clarification.
  submission_form   Bid form, declaration, undertaking.
  supporting        Supporting evidence (registration cert, PAN, ITR, etc.).
  unknown           Could not classify confidently.

A filename is weak evidence.  Primary signals are headings, explicit identifiers,
first-page text, sheet names and table headers.  When signals conflict the
function returns the highest-confidence role with a list of reasons and a
flag indicating low confidence.

Output schema
-------------
{
    "role":        str,          # one of the roles above
    "secondary":   list[str],    # additional applicable roles (e.g. ["eligibility"])
    "confidence":  "high" | "medium" | "low",
    "reasons":     list[str],    # human-readable evidence strings
    "warnings":    list[str],    # e.g. "foreign_tender", "missing_primary"
}

NOTE: This module never claims calibrated numeric confidence.  The labels
"high / medium / low" are qualitative and are not based on a trained classifier.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Signal tables
# ---------------------------------------------------------------------------

_AMENDMENT_KEYWORDS = re.compile(
    r"\b(corrigendum|addendum|amendment|clarification|erratum|revision|"
    r"शुद्धि\s*पत्र|संशोधन|स्पष्टीकरण)\b",
    re.I,
)
_MAIN_BID_PATTERNS = re.compile(
    r"\b(notice inviting tender|NIT|request for proposal|RFP|request for quotation|"
    r"RFQ|bid\s+document|निविदा\s+आमंत्रण|निविदा\s+सूचना|GEM/\d{4}/[A-Z]+/\d+)\b",
    re.I,
)
_BOQ_KEYWORDS = re.compile(
    r"\b(bill of quantities|BOQ|schedule of requirements|SOR|price\s+schedule|"
    r"rate\s+schedule|financial\s+bid|commercial\s+bid|मूल्य\s+अनुसूची|"
    r"बिल\s+ऑफ\s+क्वांटिटी)\b",
    re.I,
)
_TECH_SPEC_KEYWORDS = re.compile(
    r"\b(technical\s+specification|technical\s+requirement|scope\s+of\s+work|SOW|"
    r"तकनीकी\s+विनिर्देश|कार्य\s+का\s+दायरा)\b",
    re.I,
)
_ELIGIBILITY_KEYWORDS = re.compile(
    r"\b(eligibility\s+criteria|qualification\s+criteria|pre-qualification|"
    r"turnover\s+criteria|experience\s+criteria|पात्रता\s+मानदंड|"
    r"अर्हता\s+मानदंड)\b",
    re.I,
)
_SUBMISSION_FORM_KEYWORDS = re.compile(
    r"\b(bid\s+form|declaration|undertaking|affidavit|certificate\s+of\s+compliance|"
    r"घोषणापत्र|शपथ\s+पत्र|प्रतिज्ञापत्र)\b",
    re.I,
)
_SUPPORTING_KEYWORDS = re.compile(
    r"\b(income\s+tax\s+return|ITR|PAN\s+card|GST\s+registration|"
    r"Udyam|MSME|registration\s+certificate|bank\s+statement|balance\s+sheet|"
    r"आयकर\s+रिटर्न|जीएसटी\s+पंजीकरण)\b",
    re.I,
)
_TERMS_KEYWORDS = re.compile(
    r"\b(general\s+conditions|terms\s+and\s+conditions|GCC|SCC|special\s+conditions|"
    r"सामान्य\s+शर्तें|विशेष\s+शर्तें)\b",
    re.I,
)
_TENDER_ID_PATTERN = re.compile(
    r"(GEM/\d{4}/[A-Z]+/\d+|[A-Z]{2,10}/\d{4}-\d{2,4}/\w+-\d+|"
    r"(?:NIT|RFP|RFQ|TENDER)[:\s#]+[\w/-]+)",
    re.I,
)
# Foreign tender signals (non-Indian procurement language)
_FOREIGN_SIGNALS = re.compile(
    r"\b(invitation\s+to\s+bid|ITB|FIDIC|World\s+Bank|ADB|EU\s+procurement|"
    r"OJEU|UNCITRAL)\b",
    re.I,
)

_SHEET_BOQ = re.compile(r"\b(BOQ|bill\s*of\s*quantities|price\s*schedule|rate\s*schedule)\b", re.I)
_SHEET_SPEC = re.compile(r"\b(specification|technical|annexure\s*[A-Z]|scope)\b", re.I)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def classify_role(
    *,
    display_name: str,
    text_sample: str = "",
    sheet_names: Optional[list[str]] = None,
    first_headings: Optional[list[str]] = None,
) -> dict:
    """Classify a document's role from its display name and text signals.

    Args:
        display_name:    Original filename shown to the user.
        text_sample:     First ~2000 characters of text from the document.
        sheet_names:     Worksheet names for spreadsheet files.
        first_headings:  First 5–10 headings extracted from the document.

    Returns:
        Classification dict (see module docstring for schema).
    """
    reasons: list[str] = []
    warnings: list[str] = []
    secondary: list[str] = []

    combined_text = " ".join(filter(None, [
        display_name,
        text_sample[:2000] if text_sample else "",
        " ".join(first_headings or []),
        " ".join(sheet_names or []),
    ]))

    # --- Foreign tender detection ---
    if _FOREIGN_SIGNALS.search(combined_text):
        warnings.append("foreign_tender")
        reasons.append("Foreign procurement language detected; verify applicability.")

    # --- Tender ID extraction ---
    ids_found = _TENDER_ID_PATTERN.findall(combined_text)
    if ids_found:
        reasons.append(f"Tender ID found: {ids_found[0][:60]}")

    # --- Score each role ---
    scores: dict[str, int] = {}

    # Amendment is highest priority — an explicit corrigendum overrides everything
    if _AMENDMENT_KEYWORDS.search(combined_text):
        scores["amendment"] = scores.get("amendment", 0) + 10
        reasons.append("Amendment/corrigendum keyword detected.")

    # Main bid
    if _MAIN_BID_PATTERNS.search(combined_text):
        scores["main_bid"] = scores.get("main_bid", 0) + 8
        reasons.append("NIT/RFP/bid-document keyword detected.")
    if ids_found:
        scores["main_bid"] = scores.get("main_bid", 0) + 4

    # BOQ — sheet names are strong evidence
    if sheet_names:
        for sn in sheet_names:
            if _SHEET_BOQ.search(sn):
                scores["financial_boq"] = scores.get("financial_boq", 0) + 10
                reasons.append(f"BOQ sheet name: '{sn}'")
    if _BOQ_KEYWORDS.search(combined_text):
        scores["financial_boq"] = scores.get("financial_boq", 0) + 6

    # Technical spec
    if sheet_names:
        for sn in sheet_names:
            if _SHEET_SPEC.search(sn):
                scores["technical_spec"] = scores.get("technical_spec", 0) + 6
    if _TECH_SPEC_KEYWORDS.search(combined_text):
        scores["technical_spec"] = scores.get("technical_spec", 0) + 5

    # Eligibility
    if _ELIGIBILITY_KEYWORDS.search(combined_text):
        scores["eligibility"] = scores.get("eligibility", 0) + 6
        reasons.append("Eligibility/qualification keyword detected.")

    # Submission form
    if _SUBMISSION_FORM_KEYWORDS.search(combined_text):
        scores["submission_form"] = scores.get("submission_form", 0) + 6

    # Supporting documents
    if _SUPPORTING_KEYWORDS.search(combined_text):
        scores["supporting"] = scores.get("supporting", 0) + 5

    # Terms and conditions
    if _TERMS_KEYWORDS.search(combined_text):
        scores["terms"] = scores.get("terms", 0) + 5

    # Filename hints (weak, lowest weight)
    stem = Path(display_name).stem.lower()
    _FILENAME_HINTS: list[tuple[re.Pattern, str, int]] = [
        (re.compile(r"corrigendum|addendum|amendment|erratum", re.I), "amendment", 3),
        (re.compile(r"boq|bill.of.quant|price.schedule|financial.bid", re.I), "financial_boq", 3),
        (re.compile(r"tech.spec|technical|scope.of.work|sow", re.I), "technical_spec", 2),
        (re.compile(r"eligib|qualification|criteria", re.I), "eligibility", 2),
        (re.compile(r"terms|conditions|gcc|scc", re.I), "terms", 2),
        (re.compile(r"nit|rfp|rfq|tender|bid.doc", re.I), "main_bid", 2),
        (re.compile(r"form|declaration|undertaking|affidavit", re.I), "submission_form", 2),
    ]
    for pattern, role, weight in _FILENAME_HINTS:
        if pattern.search(stem):
            scores[role] = scores.get(role, 0) + weight

    # --- Pick winner ---
    if not scores:
        return {
            "role": "unknown",
            "secondary": [],
            "confidence": "low",
            "reasons": reasons or ["No classification signals found."],
            "warnings": warnings,
        }

    winner = max(scores, key=scores.__getitem__)
    top_score = scores[winner]

    # Secondary roles: anything within 3 points of winner (excluding winner)
    for role, score in scores.items():
        if role != winner and score >= top_score - 3 and score > 0:
            secondary.append(role)

    # Confidence
    if top_score >= 8:
        confidence = "high"
    elif top_score >= 5:
        confidence = "medium"
    else:
        confidence = "low"
        reasons.append("Weak classification signals; manual review recommended.")

    return {
        "role": winner,
        "secondary": secondary,
        "confidence": confidence,
        "reasons": reasons,
        "warnings": warnings,
    }
