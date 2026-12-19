"""Mandatory document checklist extraction with category recognition."""
from __future__ import annotations

import hashlib
import re
from typing import Any, Optional

# (canonical label, recognition pattern).  Kept recognisable to users.
_CATEGORIES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("PAN Card", re.compile(r"(?i)PAN\s+(?:card|registration)")),
    ("GST Registration Certificate", re.compile(r"(?i)GST\s+(?:registration|certificate)")),
    ("Income Tax Returns", re.compile(r"(?i)(?:income\s+tax\s+return|ITR)\b")),
    ("Audited Balance Sheet", re.compile(r"(?i)audited\s+balance\s+sheet")),
    ("Profit and Loss Statement", re.compile(r"(?i)profit\s+and\s+loss")),
    ("CA-Certified Turnover Certificate", re.compile(
        r"(?i)(?:CA|chartered\s+accountant|cost\s+accountant)[^.]{0,60}turnover|turnover[^.]{0,40}certificate")),
    ("Work Order", re.compile(r"(?i)work\s+(?:order|contract)")),
    ("Completion Certificate", re.compile(r"(?i)completion\s+certificate")),
    ("Experience Certificate", re.compile(r"(?i)experience\s+(?:certificate|criteria)")),
    ("Udyam Registration", re.compile(r"(?i)udyam|MSE/Startup\s+Certificate|MSME\s+registration")),
    ("Startup Recognition", re.compile(r"(?i)startup\s+(?:recognition|certificate)")),
    ("Non-Blacklisting Declaration", re.compile(
        r"(?i)(?:not\s+been\s+)?blacklist(?:ed)?\s+undertaking|blacklisting")),
    ("Character Certificate", re.compile(r"(?i)character\s+certificate")),
    ("Solvency Certificate", re.compile(r"(?i)solvency\s+certificate")),
    ("OEM Authorization Certificate", re.compile(r"(?i)OEM\s+(?:authorization|authorisation)")),
    ("OEM Annual Turnover", re.compile(r"(?i)OEM\s+(?:average\s+)?annual\s+turnover")),
    ("ISO Certification", re.compile(r"(?i)ISO\s*(?:\d{4,5})?\s*(?:certification|certificate)?\b")),
    ("EMD Receipt or Instrument", re.compile(
        r"(?i)(?:EMD|earnest\s+money)[^.]{0,30}(?:receipt|instrument|proof|DD|FDR)")),
    ("Tender Fee Receipt", re.compile(r"(?i)tender\s+fee\s+receipt")),
    ("Digital Signature Certificate", re.compile(r"(?i)digital\s+signature|DSC\b")),
    ("Signed Tender Documents", re.compile(r"(?i)(?:signed|duly\s+filled)[^.]{0,20}tender\s+documents?")),
    ("Local Office Address Proof", re.compile(r"(?i)(?:local|registered)\s+(?:office|address)[^.]{0,30}proof")),
    ("Bank Details", re.compile(r"(?i)bank\s+(?:details|account|statement)")),
)

_GE_REQUIRED_LINE = re.compile(
    r"(?i)documents?\s+required\s+from\s+seller|विक्रेता\s+से\s+मांगे\s+गए\s+दस्तावेज़",
)
_UPLOAD_OBLIGATION = re.compile(
    r"(?i)(?:bidder|bidder[s]?|seller|निविदाकार)[^.]{0,40}?(?:shall|should|must)\s+(?:be\s+)?(?:upload|submit)",
)
_CHECKLIST_SECTION = re.compile(r"(?i)checklist|documents?\s+required|अनिवार्य\s+दस्तावेज|आवश्यक\s+अभिलेख", )
_CONDITIONAL_MARKER = re.compile(r"(?i)if\s+any|if\s+applicable|requested\s+in\s+atc|optional")
_VERIFIED_TURNOVER = re.compile(r"(?i)Bidder\s+Turnover|bidder\s+turnover")
_PAST_PERFORMANCE = re.compile(r"(?i)Past\s+Performance")


def _split_top_level(line: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for char in line:
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        if char == "," and depth == 0:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return [p.strip() for p in parts if p.strip()]


def _canonical_for(item_text: str) -> Optional[str]:
    for label, pattern in _CATEGORIES:
        if pattern.search(item_text):
            return label
    return None


def _item_key(label: str) -> str:
    normalized = " ".join(label.strip().lower().split())
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:10]
    slug = re.sub(r"[^\w]+", "_", normalized)[:48].strip("_")
    return f"{slug or 'item'}_{digest}"


def _make_item(label: str, *, conditional: bool, page: int, document_id: str,
               exact_text: str) -> dict[str, Any]:
    return {
        "item_key": _item_key(label),
        "label": label,
        "applicability": "conditional" if conditional else "mandatory",
        "source": {
            "document_id": document_id,
            "page": page,
            "exact_text": exact_text[:400],
        },
        "sources": [{
            "document_id": document_id,
            "page": page,
            "exact_text": exact_text[:400],
        }],
        "verification_status": "source_verified",
    }


_HINDI = (
    ("PAN Card", r"पैन कार्ड"),
    ("GST Registration Certificate", r"जी[०0.]?एस[०0.]?टी[०0.]? पंजीकरण"),
    ("Income Tax Returns", r"आयकर रिटर्न"),
    ("Character Certificate", r"चरित्र प्रमाण"),
    ("Completion Certificate", r"कार्य पूर्णता प्रमाण"),
    ("Experience Certificate", r"अनुभव प्रमाण"),
    ("Udyam Registration", r"उद्यम पंजीकरण"),
    ("Digital Signature Certificate", r"डिजिटल हस्ताक्षर"),
)
_SELLER = re.compile(r"documents?\s+required\s+from\s+seller\s*[:\-]?\s*"
                     r"([A-Za-z0-9 /(),.&_\-]+(?:\n[ A-Za-z0-9/(),.&_\-]+){0,8})", re.I)
_OBLIGATION = re.compile(r"\b(?:upload|submit|enclose|furnish|attach)\b|प्रस्तुत|संलग्न|अनिवार्य|अपलोड", re.I)


def extract_checklist(clauses, *, document_id, full_text_by_page=None):
    from .financial import financial_years
    items = {}

    def add(label, quote, page, kind, qualifier):
        if re.search(r"not required|need not|not necessary", qualifier, re.I):
            return
        conditional = bool(_CONDITIONAL_MARKER.search(qualifier) or re.search(
            r"if claiming|seeking exemption|यदि|लागू होने", qualifier, re.I))
        row = _make_item(label, conditional=conditional, page=page, document_id=document_id, exact_text=quote)
        if re.search(r"\boptional\b|वैकल्पिक", qualifier, re.I):
            row["applicability"] = "optional"
        row["source"]["exact_text"] = quote
        row["sources"] = [row["source"]]
        mode = re.search(r"physical|online|मूल प्रति|ऑनलाइन", qualifier, re.I)
        validity = re.search(r"valid for\s+\d+\s+(?:days?|months?|years?)", qualifier, re.I)
        deadline = re.search(r"(?:submit by|before)\s+\d{1,2}[-./]\d{1,2}[-./]\d{4}(?:\s+\d{1,2}:\d\d)?", qualifier, re.I)
        row.update(kind=kind, financial_years=financial_years(qualifier),
                   submission_mode=mode[0] if mode else None, validity=validity[0] if validity else None,
                   deadline=deadline[0] if deadline else None,
                   original_required=bool(re.search(r"\boriginal\b|मूल प्रति", qualifier, re.I)),
                   self_attested=bool(re.search(r"self.attested|स्वप्रमाणित", qualifier, re.I)))
        key = (label.casefold(), row["applicability"], tuple(row["financial_years"]))
        if key not in items:
            items[key] = row
        elif row["source"] not in items[key]["sources"]:
            items[key]["sources"].append(row["source"])

    for page, text in (full_text_by_page or {}).items():
        for m in _SELLER.finditer(text):
            value = re.split(r"\n\s*(?:\d+\s*/\s*\d+|Bid to|Past Performance\s*[:%]|Type of Bid)", m[1])[0]
            for part in _split_top_level(" ".join(value.split())):
                add(part, m[0].strip(), page, "seller", part)
    for clause in clauses:
        if _GE_REQUIRED_LINE.search(clause["text"]):
            continue
        for line in re.split(r"(?<=।)|\.\s+(?=[A-Z])", clause["text"]):
            if not _OBLIGATION.search(line) and not clause["heading"].startswith("documents:"):
                continue
            for label, regex in _CATEGORIES:
                if regex.search(line) and label not in {"OEM Annual Turnover"}:
                    if label == "Experience Certificate" and "certificate" not in line.lower():
                        continue
                    add(label, line.strip(), clause["page"], "clause", line)
            for label, pattern in _HINDI:
                if re.search(pattern, line):
                    add(label, line.strip(), clause["page"], "clause", line)
    return list(items.values())
