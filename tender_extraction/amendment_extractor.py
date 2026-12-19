"""Deterministic offline amendment & revision-instruction extractor (Phase 4.3C).

Extracts structured ``RevisionInstruction`` records from corrigenda, addenda,
and before-and-after tables in PDF, DOCX, and spreadsheet sources without an LLM.

Design invariants
-----------------
* Never let an amendment's "before / existing" column emit as an active requirement.
* Validate target clause/field/lot and old-value match before marking matched.
* Preserve original date strings and timezone expressions; never invent times.
* Never mark an amendment as "no changes" if it could not be parsed.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Optional

from tender_extraction.normalization import parse_inr_amount

# ---------------------------------------------------------------------------
# Data contracts (4.3B)
# ---------------------------------------------------------------------------

@dataclass
class RevisionInstruction:
    """One proposed or verified change from an amendment/corrigendum."""
    instruction_id: str
    source_doc_id: str
    source_doc_name: str = ""
    target_doc_id: Optional[str] = None
    target_bid_id: Optional[str] = None
    target_clause: Optional[str] = None
    target_sheet_range: Optional[str] = None
    field: str = ""
    old_value: Any = None
    new_value: Any = None
    old_raw_text: str = ""
    new_raw_text: str = ""
    lot: Optional[str] = None
    subject: str = "bidder"
    geographic_scope: Optional[str] = None
    operation: str = "replace"  # add | replace | delete | extend | clarify | supersede
    amendment_number: Optional[str] = None
    issue_date: Optional[str] = None
    effective_date: Optional[str] = None
    ordering_evidence: Optional[str] = None
    predecessor_amendment: Optional[str] = None
    replaces_all_prior: bool = False
    excerpt: str = ""
    evidence_id: Optional[str] = None
    match_status: str = "proposed"  # proposed | matched | ambiguous | unmatched


# ---------------------------------------------------------------------------
# Pattern tables (English & Hindi)
# ---------------------------------------------------------------------------

_AMENDMENT_HEADER_RE = re.compile(
    r"\b(corrigendum|addendum|amendment|erratum|clarification)\b|"
    r"(शुद्धि\s*पत्र|संशोधन|स्पष्टीकरण)",
    re.I,
)
_AMENDMENT_NUM_RE = re.compile(
    r"(?:corrigendum|addendum|amendment|शुद्धि\s*पत्र|संशोधन)\s*(?:no\.?|number|#)?\s*[:\-]?\s*([A-Z0-9\-]+)",
    re.I,
)
_PREDECESSOR_RE = re.compile(
    r"(?:supersedes|amends|modifies|in\s+continuation\s+of|replaces)\s+"
    r"(?:corrigendum|addendum|amendment)\s*(?:no\.?|#)?\s*([A-Z0-9\-]+)",
    re.I,
)
_ISSUE_DATE_RE = re.compile(
    r"(?:dated|issue\s*date|दिनांक)\s*[:\-]?\s*(\d{1,2}[-./]\d{1,2}[-./]\d{2,4}(?:\s+\d{1,2}:\d{2}(?:\s*[A-Z]{2,4})?)?|\d{1,2}\s+[A-Za-z]+\s+\d{4})",
    re.I,
)
_EFFECTIVE_DATE_RE = re.compile(
    r"(?:effective\s*(?:from|date)|w\.e\.f\.?|प्रभावी\s*तिथि)\s*[:\-]?\s*(\d{1,2}[-./]\d{1,2}[-./]\d{2,4}|\d{1,2}\s+[A-Za-z]+\s+\d{4})",
    re.I,
)
_LOT_RE = re.compile(r"\b(Lot\s*[A-Z0-9]+)\b", re.I)
_CLAUSE_RE = re.compile(r"(?:clause|section|para|खंड)\s*([0-9]+(?:\.[0-9]+)*)", re.I)

_NUMBER_MONEY = r"(?:₹|Rs\.?|INR)?\s*\d[\d,]*(?:\.\d+)?(?:\s*(?:lakhs?|crores?|thousand))?"

# "in place of X, read Y" / "instead of X shall read Y" / "For X read Y"
_IN_PLACE_OF_EN = re.compile(
    rf"(?:in\s+place\s+of|instead\s+of|\bfor\b)\s+['\"]?([^'\";\n]{{1,80}}?)['\"]?\s*(?:,|please)?\s*(?:shall\s+(?:now\s+)?)?read\s+(?:as\s+)?['\"]?([^'\";\n]{{1,80}}?)['\"]?(?=\.\s*$|[;\n]|$)",
    re.I,
)
# Hindi: "X के स्थान पर Y पढ़ा जाए / संशोधित"
_IN_PLACE_OF_HI = re.compile(
    r"([^\s।\n][^।\n]{0,60}?)\s+के\s+स्थान\s+पर\s+([^\s।\n][^।\n]{0,60}?)(?:\s+(?:पढ़ा\s+जाए|संशोधित|माना\s+जाए))?(?:[।.\n]|$)",
    re.I,
)
# Deletion: "Clause X stands deleted" / "निरस्त"
_DELETE_RE = re.compile(
    r"(?:(clause|section|para|requirement|खंड)\s*([0-9]+(?:\.[0-9]+)*)?[^.\n।]{0,80}?)\s*(?:stands\s+deleted|is\s+hereby\s+deleted|निरस्त\s+किया\s+जाता\s+है|हटाया\s+जाता\s+है)",
    re.I,
)
# Deadline extension: "Submission deadline ... extended up to ..." / "अंतिम तिथि बढ़ाई गई"
_EXTEND_RE = re.compile(
    r"(?:submission\s+deadline|bid\s+end\s+date(?:/time)?|last\s+date(?:\s+of\s+submission)?|अंतिम\s+तिथि)"
    r"[^.\n।]{0,60}?(?:extended\s+(?:up\s+to|to|till)|बढ़ा(?:ई|कर)\s*(?:गई|कर)?)\s*[:\-]?\s*"
    r"(\d{1,2}[-./]\d{1,2}[-./]\d{4}(?:\s+\d{1,2}:\d{2}(?::\d{2})?(?:\s*[A-Z]{2,5})?)?|\d{1,2}\s+[A-Za-z]+\s+\d{4}(?:\s+till\s+\d{4}\s+Hrs)?)",
    re.I,
)


def _infer_field(context_text: str) -> str:
    low = (context_text or "").lower()
    if "average" in low and "turnover" in low or "औसत" in low and "कारोबार" in low:
        return "min_avg_annual_turnover"
    if "turnover" in low or "कारोबार" in low:
        return "annual_turnover"
    if "emd" in low or "earnest money" in low or "बयाना" in low:
        if "required" in low or "waiv" in low or "आवश्यक" in low:
            return "emd_required"
        return "emd_amount"
    if "epbg" in low or "performance" in low or "निष्पादन" in low:
        return "epbg_percentage"
    if "experience" in low or "अनुभव" in low:
        return "min_experience_years"
    if "opening" in low or "खोलने" in low:
        return "bid_opening_date"
    if "deadline" in low or "submission" in low or "bid end" in low or "अंतिम तिथि" in low:
        return "submission_deadline"
    if "validity" in low or "वैधता" in low:
        return "bid_validity_days"
    if "estimated" in low or "अनुमानित" in low:
        return "estimated_bid_value"
    if "contract period" in low or "duration" in low or "अनुबंध अवधि" in low:
        return "contract_period"
    if "office" in low or "कार्यालय" in low:
        return "local_office"
    return "general_clause"


def _parse_typed_value(field_name: str, raw: str) -> Any:
    text = (raw or "").strip()
    if not text:
        return None
    if field_name in ("min_avg_annual_turnover", "annual_turnover", "emd_amount", "estimated_bid_value"):
        amt = parse_inr_amount(text)
        return amt if amt is not None else text
    if field_name == "emd_required":
        if re.search(r"\b(no|not\s+required|waived|exempt|नहीं)\b", text, re.I):
            return False
        if re.search(r"\b(yes|required|आवश्यक)\b", text, re.I):
            return True
    if field_name in ("min_experience_years", "bid_validity_days"):
        m = re.search(r"\d+", text)
        return int(m.group(0)) if m else text
    if field_name == "epbg_percentage":
        m = re.search(r"\d+(?:\.\d+)?", text)
        return float(m.group(0)) if m else text
    return text


def _normalize_lot(text: str) -> Optional[str]:
    m = _LOT_RE.search(text or "")
    if not m:
        return None
    # Canonicalize "lot a" -> "Lot A"
    parts = m.group(1).split()
    if len(parts) == 2:
        return f"Lot {parts[1].upper()}"
    return m.group(1).title()


def _inst_id(doc_id: str, idx: int, seed: str) -> str:
    h = hashlib.sha256(f"{doc_id}:{idx}:{seed}".encode("utf-8")).hexdigest()[:10]
    return f"{doc_id}:inst:{idx}:{h}"


def extract_amendments_from_text(
    text: str,
    *,
    document_id: str,
    document_name: str,
    role: str = "unknown",
    evidence_id: Optional[str] = None,
) -> list[RevisionInstruction]:
    """Extract deterministic revision instructions from document text."""
    if not text or not (_AMENDMENT_HEADER_RE.search(text) or role == "amendment"):
        return []

    instructions: list[RevisionInstruction] = []
    idx = 0

    amend_num_m = _AMENDMENT_NUM_RE.search(text[:1500])
    amend_num = amend_num_m.group(1) if amend_num_m else None
    pred_m = _PREDECESSOR_RE.search(text[:2000])
    pred_num = pred_m.group(1) if pred_m else None
    issue_m = _ISSUE_DATE_RE.search(text[:2000])
    issue_date = issue_m.group(1) if issue_m else None
    eff_m = _EFFECTIVE_DATE_RE.search(text[:2000])
    eff_date = eff_m.group(1) if eff_m else None
    replaces_all = bool(re.search(r"replaces\s+(?:both|all\s+prior)", text, re.I))

    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue

        clause_m = _CLAUSE_RE.search(s)
        clause = clause_m.group(1) if clause_m else None
        lot = _normalize_lot(s)
        subject = "oem" if re.search(r"\bOEM\b", s) else "bidder"

        # 1. Extension
        ext_m = _EXTEND_RE.search(s)
        if ext_m:
            idx += 1
            field_name = "bid_opening_date" if re.search(r"opening", s, re.I) else "submission_deadline"
            new_raw = ext_m.group(1).strip()
            instructions.append(RevisionInstruction(
                instruction_id=_inst_id(document_id, idx, s),
                source_doc_id=document_id,
                source_doc_name=document_name,
                target_clause=clause,
                field=field_name,
                new_value=new_raw,
                new_raw_text=new_raw,
                lot=lot,
                subject=subject,
                operation="extend",
                amendment_number=amend_num,
                issue_date=issue_date,
                effective_date=eff_date,
                predecessor_amendment=pred_num,
                replaces_all_prior=replaces_all,
                excerpt=s[:400],
                evidence_id=evidence_id,
            ))
            continue

        # 2. Deletion
        del_m = _DELETE_RE.search(s)
        if del_m:
            idx += 1
            field_name = _infer_field(s)
            instructions.append(RevisionInstruction(
                instruction_id=_inst_id(document_id, idx, s),
                source_doc_id=document_id,
                source_doc_name=document_name,
                target_clause=clause or (del_m.group(2) if del_m.lastindex and del_m.lastindex >= 2 else None),
                field=field_name,
                operation="delete",
                lot=lot,
                subject=subject,
                amendment_number=amend_num,
                issue_date=issue_date,
                effective_date=eff_date,
                predecessor_amendment=pred_num,
                excerpt=s[:400],
                evidence_id=evidence_id,
            ))
            continue

        # 3. English "in place of X read Y"
        rep_en = _IN_PLACE_OF_EN.search(s)
        if rep_en:
            idx += 1
            old_raw = rep_en.group(1).strip()
            new_raw = rep_en.group(2).strip()
            field_name = _infer_field(s)
            instructions.append(RevisionInstruction(
                instruction_id=_inst_id(document_id, idx, s),
                source_doc_id=document_id,
                source_doc_name=document_name,
                target_clause=clause,
                field=field_name,
                old_value=_parse_typed_value(field_name, old_raw),
                new_value=_parse_typed_value(field_name, new_raw),
                old_raw_text=old_raw,
                new_raw_text=new_raw,
                lot=lot,
                subject=subject,
                operation="replace",
                amendment_number=amend_num,
                issue_date=issue_date,
                effective_date=eff_date,
                predecessor_amendment=pred_num,
                replaces_all_prior=replaces_all,
                excerpt=s[:400],
                evidence_id=evidence_id,
            ))
            continue

        # 4. Hindi "X के स्थान पर Y"
        rep_hi = _IN_PLACE_OF_HI.search(s)
        if rep_hi:
            idx += 1
            old_raw = rep_hi.group(1).strip()
            new_raw = rep_hi.group(2).strip()
            field_name = _infer_field(s)
            instructions.append(RevisionInstruction(
                instruction_id=_inst_id(document_id, idx, s),
                source_doc_id=document_id,
                source_doc_name=document_name,
                target_clause=clause,
                field=field_name,
                old_value=_parse_typed_value(field_name, old_raw),
                new_value=_parse_typed_value(field_name, new_raw),
                old_raw_text=old_raw,
                new_raw_text=new_raw,
                lot=lot,
                subject=subject,
                operation="replace",
                amendment_number=amend_num,
                issue_date=issue_date,
                effective_date=eff_date,
                predecessor_amendment=pred_num,
                replaces_all_prior=replaces_all,
                excerpt=s[:400],
                evidence_id=evidence_id,
            ))

    return instructions


def extract_amendments_from_table_rows(
    rows: list[list[str]],
    *,
    document_id: str,
    document_name: str,
    amendment_number: Optional[str] = None,
    issue_date: Optional[str] = None,
    evidence_id: Optional[str] = None,
) -> list[RevisionInstruction]:
    """Parse before-and-after comparison tables into RevisionInstruction objects."""
    if len(rows) < 2:
        return []

    headers = [str(h or "").strip().lower() for h in rows[0]]
    col_clause = next((i for i, h in enumerate(headers) if any(k in h for k in ("clause", "section", "sl", "item", "खंड"))), None)
    col_old = next((i for i, h in enumerate(headers) if any(k in h for k in ("existing", "previous", "earlier", "before", "original", "for", "पूर्व", "वर्तमान"))), None)
    col_new = next((i for i, h in enumerate(headers) if any(k in h for k in ("revised", "amended", "new", "read as", "संशोधित", "नया"))), None)
    col_lot = next((i for i, h in enumerate(headers) if "lot" in h), None)

    if col_old is None or col_new is None:
        return []

    instructions: list[RevisionInstruction] = []
    for r_idx, row in enumerate(rows[1:], start=1):
        if len(row) <= max(col_old, col_new):
            continue
        old_raw = str(row[col_old] or "").strip()
        new_raw = str(row[col_new] or "").strip()
        if not old_raw and not new_raw:
            continue
        clause_raw = str(row[col_clause] or "").strip() if col_clause is not None and col_clause < len(row) else ""
        lot_raw = str(row[col_lot] or "").strip() if col_lot is not None and col_lot < len(row) else ""
        combined_ctx = f"{clause_raw} {old_raw} {new_raw}"
        field_name = _infer_field(combined_ctx)
        lot = _normalize_lot(lot_raw or combined_ctx)
        subject = "oem" if re.search(r"\bOEM\b", combined_ctx) else "bidder"

        op = "delete" if re.search(r"\b(deleted|withdrawn|omitted|निरस्त)\b", new_raw, re.I) else "replace"
        clause_m = _CLAUSE_RE.search(clause_raw)
        clause = clause_m.group(1) if clause_m else (clause_raw or None)

        instructions.append(RevisionInstruction(
            instruction_id=_inst_id(document_id, r_idx, combined_ctx),
            source_doc_id=document_id,
            source_doc_name=document_name,
            target_clause=clause,
            field=field_name,
            old_value=_parse_typed_value(field_name, old_raw),
            new_value=None if op == "delete" else _parse_typed_value(field_name, new_raw),
            old_raw_text=old_raw,
            new_raw_text=new_raw,
            lot=lot,
            subject=subject,
            operation=op,
            amendment_number=amendment_number,
            issue_date=issue_date,
            excerpt=f"{clause_raw}: {old_raw} -> {new_raw}".strip(" :"),
            evidence_id=evidence_id,
        ))
    return instructions


def extract_amendments_for_document(
    file_path: Path,
    *,
    document_id: str,
    display_name: str,
    role: str = "unknown",
    text_pages: Optional[list[str]] = None,
) -> list[RevisionInstruction]:
    """Extract all text and table RevisionInstructions for a PDF, DOCX, or spreadsheet."""
    suffix = Path(display_name).suffix.lower() or file_path.suffix.lower()
    all_inst: list[RevisionInstruction] = []

    if suffix == ".pdf":
        import fitz
        with fitz.open(str(file_path)) as pdf:
            full_text_parts = []
            for p_idx, page in enumerate(pdf):
                p_text = (text_pages[p_idx] if text_pages and p_idx < len(text_pages) else page.get_text()) or ""
                full_text_parts.append(p_text)
                # Comparison tables must have a new-value header. Fall back to
                # geometry for amendments and pages without usable native text.
                if (role != "amendment" and len(p_text.strip()) > 80
                        and not re.search(r"revised|amended|new|read\s+as|संशोधित|नया", p_text, re.I)):
                    continue
                try:
                    for tbl in page.find_tables().tables:
                        rows = [[str(c or "").strip() for c in r] for r in tbl.extract()]
                        all_inst.extend(extract_amendments_from_table_rows(
                            rows,
                            document_id=document_id,
                            document_name=display_name,
                            evidence_id=f"{document_id}:page:{p_idx + 1}",
                        ))
                except Exception:
                    pass
            all_inst.extend(extract_amendments_from_text(
                "\n".join(full_text_parts),
                document_id=document_id,
                document_name=display_name,
                role=role,
                evidence_id=f"{document_id}:page:1",
            ))
    elif suffix == ".docx":
        import docx
        d = docx.Document(str(file_path))
        full_text = "\n".join(p.text for p in d.paragraphs if p.text)
        for t_idx, tbl in enumerate(d.tables, start=1):
            rows = [[(c.text or "").strip() for c in r.cells] for r in tbl.rows]
            all_inst.extend(extract_amendments_from_table_rows(
                rows,
                document_id=document_id,
                document_name=display_name,
                evidence_id=f"{document_id}:table:{t_idx}",
            ))
        all_inst.extend(extract_amendments_from_text(
            full_text,
            document_id=document_id,
            document_name=display_name,
            role=role,
            evidence_id=f"{document_id}:para:1",
        ))

    # Deduplicate by (field, lot, operation, new_raw_text)
    seen: set[tuple] = set()
    unique: list[RevisionInstruction] = []
    for inst in all_inst:
        k = (inst.field, inst.lot, inst.operation, inst.new_raw_text, inst.target_clause)
        if k not in seen:
            seen.add(k)
            unique.append(inst)
    return unique
