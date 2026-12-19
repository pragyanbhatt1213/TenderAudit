"""Unified multi-format document adapter for TenderAudit packages (Phase 4.2D/4.2E).

Handles content verification, source block extraction, typed BOQ extraction,
and bounded preview rendering across:
  PDF, DOCX, XLSX, XLS, CSV, JPG/JPEG, PNG.

Design invariants
-----------------
* Never invent PDF page numbers or PDF bounding boxes for DOCX/XLSX/CSV/image
  sources; each format uses its native locator schema.
* Never evaluate spreadsheet formulas or infer 0 from a missing formula cache.
* Preserve original raw text alongside typed values and Decimal strings.
"""
from __future__ import annotations

import logging
import re
import zipfile
from decimal import Decimal
from pathlib import Path
from typing import Any, Optional

from ingestion.spreadsheet import read_csv, read_xls, read_xlsx

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Content / magic-byte verification (4.2C)
# ---------------------------------------------------------------------------

def verify_file_content(path: Path, suffix: str) -> Optional[str]:
    """Verify that file bytes match the declared container/format.

    Returns ``None`` if valid, or a user-safe error string if invalid.
    """
    if not path.is_file() or path.stat().st_size == 0:
        return "Uploaded file is empty."

    with path.open("rb") as f:
        head = f.read(16)

    if suffix == ".pdf":
        if not head.startswith(b"%PDF-"):
            return "File does not have a valid PDF header (%PDF-)."
        return None

    if suffix == ".png":
        if not head.startswith(b"\x89PNG\r\n\x1a\n"):
            return "File does not have a valid PNG signature."
        return None

    if suffix in (".jpg", ".jpeg"):
        if not head.startswith(b"\xff\xd8\xff"):
            return "File does not have a valid JPEG signature."
        return None

    if suffix in (".docx", ".xlsx"):
        if not zipfile.is_zipfile(path):
            return f"File is not a valid {suffix.upper()} Office container."
        try:
            with zipfile.ZipFile(path, "r") as zf:
                names = set(zf.namelist())
                if "[Content_Types].xml" not in names:
                    return f"File is a ZIP archive, not a valid {suffix.upper()} document."
                if suffix == ".docx" and not any(n.startswith("word/") for n in names):
                    return "File does not contain Word document parts (word/)."
                if suffix == ".xlsx" and not any(n.startswith("xl/") for n in names):
                    return "File does not contain Excel workbook parts (xl/)."
        except zipfile.BadZipFile:
            return f"Corrupt {suffix.upper()} container."
        return None

    if suffix == ".zip":
        if not zipfile.is_zipfile(path):
            return "File is not a valid ZIP archive."
        return None

    if suffix == ".xls":
        if not head.startswith(b"\xd0\xcf\x11\xe0"):
            return "File does not have a valid legacy XLS (OLE2) header."
        return None

    if suffix == ".csv":
        if b"\x00" in head:
            return "CSV file appears to contain binary NUL bytes."
        return None

    return f"Unsupported file extension '{suffix}'."


# ---------------------------------------------------------------------------
# Identity extraction (4.2B)
# ---------------------------------------------------------------------------

_PRIMARY_BID_RE = re.compile(
    r"(?:Bid\s*Number|Tender\s*(?:ID|No\.?|Ref)|NIT\s*No\.?|RFP\s*No\.?)\s*[:\-]\s*"
    r"(GEM/\d{4}/[A-Z]+/\d+|[A-Z]{2,10}/\d{4}[-/]\d{2,4}/[\w-]+)",
    re.I,
)
_GEM_ID_RE = re.compile(r"\b(GEM/\d{4}/[A-Z]+/\d+)\b", re.I)


def extract_primary_bid_id(file_path: Path, suffix: str) -> Optional[str]:
    """Extract an explicit primary tender/bid ID from the start of a document."""
    text = ""
    if suffix == ".pdf":
        try:
            import fitz
            with fitz.open(str(file_path)) as doc:
                if doc.page_count > 0:
                    text = doc[0].get_text()[:3000]
        except Exception:
            return None
    elif suffix == ".docx":
        try:
            import docx
            d = docx.Document(str(file_path))
            text = "\n".join(p.text for p in d.paragraphs[:30])[:3000]
        except Exception:
            return None
    else:
        return None

    m = _PRIMARY_BID_RE.search(text)
    if m:
        return m.group(1).upper()
    m2 = _GEM_ID_RE.search(text[:1000])
    if m2:
        return m2.group(1).upper()
    return None


# ---------------------------------------------------------------------------
# Format-specific block & evidence extraction (4.2D / 4.2E)
# ---------------------------------------------------------------------------

def _extract_rules_from_text(
    text: str,
    *,
    document_id: str,
    document_name: str,
    kind: str,
    locator: dict[str, Any],
    ocr: bool = False,
) -> list[dict[str, Any]]:
    """Apply reusable procurement text rules to non-PDF source text."""
    from tender_extraction.evidence import RULES

    found: list[dict[str, Any]] = []
    seen: set[tuple[str, Any]] = set()
    compact = " ".join((text or "").split())
    if not compact:
        return found

    for key, pattern, convert in RULES:
        for match in re.finditer(pattern, compact, re.I):
            try:
                val = convert(match[1])
            except Exception:
                continue
            if val is None:
                continue
            if key == "emd_amount" and isinstance(val, (int, float)) and val <= 0:
                continue
            if (key, val) in seen:
                continue
            seen.add((key, val))
            found.append({
                "field": key,
                "value": val,
                "source": {
                    "chunk_id": locator.get("block_id", f"{document_id}:{kind}"),
                    "page": 0,
                    "clause": locator.get("heading") or locator.get("sheet") or kind.upper(),
                    "exact_text": match[0][:400],
                    "bbox": None,
                    "document_id": document_id,
                    "document_name": document_name,
                    "kind": kind,
                    "locator": locator,
                },
                "ocr": ocr,
                "conflict": False,
            })

    # Checklist obligations in text
    for match in re.finditer(
        r"annual turnover of the bidder for last [a-z0-9]+ years|"
        r"experience required for same/similar service for past [a-z0-9]+ years?|"
        r"MSE/Startup Certificate(?: \(if any\))?|PAN Card|GST Registration|"
        r"undertaking regarding compliance to (?:technical specifications|terms and conditions)|"
        r"undertaking that the firm has not been blacklisted|ITR for last [a-z0-9]+ years|"
        r"registered local address proof of office",
        compact,
        re.I,
    ):
        val = match[0]
        if ("document", val.casefold()) in seen:
            continue
        seen.add(("document", val.casefold()))
        found.append({
            "field": "document",
            "value": val,
            "source": {
                "chunk_id": locator.get("block_id", f"{document_id}:{kind}"),
                "page": 0,
                "clause": locator.get("heading") or kind.upper(),
                "exact_text": val,
                "bbox": None,
                "document_id": document_id,
                "document_name": document_name,
                "kind": kind,
                "locator": locator,
            },
            "ocr": ocr,
            "conflict": False,
        })
    return found


def _extract_image(
    file_path: Path,
    document_id: str,
    display_name: str,
) -> dict[str, Any]:
    """Orientation-correct an image, run local OCR, and emit SourceBlocks + evidence."""
    from PIL import Image, ImageOps
    from tender_extraction.ingestion import recognize_image

    warnings: list[str] = []
    result = None
    with Image.open(file_path) as img:
        oriented = ImageOps.exif_transpose(img)
        width, height = oriented.size
        # Bound oversized images for memory safety
        max_dim = 4096
        if width > max_dim or height > max_dim:
            oriented.thumbnail((max_dim, max_dim))
            warnings.append(f"Image downscaled from {width}x{height} for safe OCR.")
            width, height = oriented.size

        try:
            result = recognize_image(oriented)
            text = result.text
        except Exception as exc:
            text = ""
            warnings.append(f"OCR unavailable for image '{display_name}': {exc}")

    block_id = f"{document_id}:image:1"
    locator = {
        "block_id": block_id,
        "width": width,
        "height": height,
        "orientation_corrected": True,
    }
    blocks = [{
        "document_id": document_id,
        "block_id": block_id,
        "kind": "image",
        "locator": locator,
        "raw_text": text.strip(),
        "ocr_engine": result.engine if result else None,
        "method": "ocr",
        "ocr": True,
        "warnings": warnings,
    }]
    evidence = _extract_rules_from_text(
        text,
        document_id=document_id,
        document_name=display_name,
        kind="image",
        locator=locator,
        ocr=True,
    )
    if not text.strip():
        warnings.append(f"Image '{display_name}' produced no readable OCR text.")

    return {
        "blocks": blocks,
        "evidence": evidence,
        "boq_items": [],
        "review_notes": warnings,
        "unreadable_pages": [1] if not text.strip() else [],
    }


def _extract_docx(
    file_path: Path,
    document_id: str,
    display_name: str,
) -> dict[str, Any]:
    """Read DOCX paragraphs and tables in document order with heading hierarchy."""
    import docx

    doc = docx.Document(str(file_path))
    blocks: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    warnings: list[str] = []

    current_heading: Optional[str] = None
    para_idx = 0
    table_idx = 0
    has_embedded = False

    # Iterate body children in true document order (paragraphs and tables interleaved)
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            para_idx += 1
            xml_str = child.xml
            if "w:drawing" in xml_str or "w:object" in xml_str or "v:imagedata" in xml_str:
                has_embedded = True
            text = (para.text or "").strip()
            if not text:
                continue
            style_name = (para.style.name or "") if para.style else ""
            if style_name.lower().startswith("heading"):
                current_heading = text[:160]

            block_id = f"{document_id}:para:{para_idx}"
            locator = {
                "block_id": block_id,
                "paragraph_index": para_idx,
                "heading": current_heading,
                "style": style_name or None,
            }
            blocks.append({
                "document_id": document_id,
                "block_id": block_id,
                "kind": "docx",
                "locator": locator,
                "raw_text": text,
                "method": "paragraph",
                "warnings": [],
            })
            evidence.extend(
                _extract_rules_from_text(
                    text,
                    document_id=document_id,
                    document_name=display_name,
                    kind="docx",
                    locator=locator,
                    ocr=False,
                )
            )
        elif isinstance(child, CT_Tbl):
            tbl = Table(child, doc)
            table_idx += 1
            headers: list[str] = []
            for r_idx, row in enumerate(tbl.rows, start=1):
                row_vals = [(c.text or "").strip() for c in row.cells]
                if r_idx == 1:
                    headers = row_vals
                row_text = " | ".join(v for v in row_vals if v)
                if not row_text:
                    continue
                block_id = f"{document_id}:table:{table_idx}:r{r_idx}"
                locator = {
                    "block_id": block_id,
                    "table": table_idx,
                    "row": r_idx,
                    "heading": current_heading,
                }
                blocks.append({
                    "document_id": document_id,
                    "block_id": block_id,
                    "kind": "docx_table",
                    "locator": locator,
                    "raw_text": row_text,
                    "headers": headers,
                    "cells": row_vals,
                    "method": "table",
                    "warnings": [],
                })
                evidence.extend(
                    _extract_rules_from_text(
                        row_text,
                        document_id=document_id,
                        document_name=display_name,
                        kind="docx",
                        locator=locator,
                        ocr=False,
                    )
                )

    if has_embedded:
        warnings.append(
            f"DOCX '{display_name}' contains embedded drawings or objects that are not extracted."
        )

    return {
        "blocks": blocks,
        "evidence": evidence,
        "boq_items": [],
        "review_notes": warnings,
        "unreadable_pages": [],
    }


def _parse_decimal_safe(val: Any) -> Optional[Decimal]:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, Decimal):
        return val
    if isinstance(val, (int, float)):
        return Decimal(str(val))
    s = str(val).strip().replace(",", "")
    s = re.sub(r"^(?:₹|Rs\.?|INR)\s*", "", s, flags=re.I)
    try:
        return Decimal(s)
    except Exception:
        return None


def _extract_spreadsheet(
    file_path: Path,
    suffix: str,
    document_id: str,
    display_name: str,
) -> dict[str, Any]:
    """Extract spreadsheet SourceBlocks, typed BOQ rows, and scalar rules."""
    if suffix == ".xlsx":
        blocks = read_xlsx(file_path, document_id=document_id)
    elif suffix == ".xls":
        blocks = read_xls(file_path, document_id=document_id)
    else:
        blocks = read_csv(file_path, document_id=document_id)

    evidence: list[dict[str, Any]] = []
    boq_items: list[dict[str, Any]] = []
    warnings: list[str] = []

    if suffix == ".xls":
        warnings.append(
            f"Legacy XLS '{display_name}' uses read-only xlrd; formulas without cached results are unavailable."
        )

    # Group blocks by (sheet, row) to reconstruct typed BOQ rows & key-value pairs
    rows_by_sheet: dict[str, dict[int, list[dict[str, Any]]]] = {}
    formula_no_cache_refs: list[str] = []

    for blk in blocks:
        loc = blk.get("locator") or {}
        sheet = str(loc.get("sheet") or "Sheet1")
        row_num = int(loc.get("row") or 0)
        rows_by_sheet.setdefault(sheet, {}).setdefault(row_num, []).append(blk)

        if blk.get("has_formula") and blk.get("typed_value") is None:
            formula_no_cache_refs.append(f"{sheet}!{loc.get('range', '?')}")

    if formula_no_cache_refs:
        warnings.append(
            f"Spreadsheet '{display_name}' has formula cell(s) without cached values "
            f"({', '.join(formula_no_cache_refs[:5])}); marked unavailable rather than 0."
        )

    for sheet, row_map in rows_by_sheet.items():
        if not row_map:
            continue
        sorted_rows = sorted(row_map)
        header_row_num = sorted_rows[0]
        section = col_quote = col_code = None
        col_desc = col_qty = col_unit = col_rate = col_total = col_lot = None
        is_boq_sheet = False

        # Scan top rows to locate the BOQ table header (supports title/banner rows above header)
        for cand_row_num in sorted_rows[:20]:
            cand_cells = sorted(row_map[cand_row_num], key=lambda b: b["locator"]["col"])
            cand_headers = [(c["locator"]["col"], str(c.get("raw_text") or "").strip().lower()) for c in cand_cells]
            c_desc = next((col for col, h in cand_headers if any(k in h for k in ("description", "item", "particular", "service", "name"))), None)
            c_qty = next((col for col, h in cand_headers if "qty" in h or "quantity" in h), None)
            c_unit = next((col for col, h in cand_headers if h in ("unit", "uom") or "unit" in h), None)
            c_rate = next((col for col, h in cand_headers if "rate" in h or "price" in h), None)
            # Public BOQs often have GST Amount before the line total, and a
            # separate amount-in-words column. Never treat a tax as the total.
            totals = [(col, h) for col, h in cand_headers
                      if "total" in h and "word" not in h and "subtotal" not in h]
            c_total = next((col for col, h in totals if "including tax" in h), None)
            if c_total is None:
                c_total = totals[0][0] if totals else next(
                    (col for col, h in cand_headers if re.match(r"^(?:line )?amount\b", h) and "word" not in h), None)
            c_lot = next((col for col, h in cand_headers if "lot" in h), None)
            # A merged "PRICE SCHEDULE ... item ..." banner is not a table.
            if c_desc is not None and any(c is not None and c != c_desc for c in (c_qty, c_rate, c_total)):
                col_quote = next((col for col, h in cand_headers
                                  if "rate" in h and ("bidder" in h or "entered by" in h)), None)
                col_code = next((col for col, h in cand_headers
                                 if "code" in h and "item" in h), None)
                header_row_num = cand_row_num
                col_desc, col_qty, col_unit, col_rate, col_total, col_lot = c_desc, c_qty, c_unit, c_rate, c_total, c_lot
                is_boq_sheet = True
                break

        for r_num in sorted_rows:
            if is_boq_sheet and r_num <= header_row_num:
                continue
            cells = sorted(row_map[r_num], key=lambda b: b["locator"]["col"])
            cell_by_idx = {c["locator"]["col"]: c for c in cells}
            # Numbered column guide (1, 2, 3, ...) immediately below the labels.
            if (is_boq_sheet and r_num == header_row_num + 1 and len(cells) >= 3
                    and all(str(c.get("typed_value")) in {str(i), f"{i}.0"} for i, c in list(cell_by_idx.items())[:5])):
                continue

            # Check key-value style rows (e.g. "Contract duration (months) | 24")
            if len(cells) >= 2:
                k_text = str(cells[0].get("raw_text") or "").strip()
                v_blk = cells[1]
                v_text = str(v_blk.get("raw_text") or "").strip()
                if k_text and v_text:
                    pair_text = f"{k_text}: {v_text}"
                    evidence.extend(
                        _extract_rules_from_text(
                            pair_text,
                            document_id=document_id,
                            document_name=display_name,
                            kind="spreadsheet",
                            locator={**v_blk["locator"], "block_id": v_blk["block_id"]},
                            ocr=False,
                        )
                    )
                    if re.search(r"contract\s+duration.*months", k_text, re.I) and v_blk.get("typed_value") is not None:
                        evidence.append({
                            "field": "contract_period",
                            "value": f"{v_blk['typed_value']} Months",
                            "source": {
                                "chunk_id": v_blk["block_id"],
                                "page": 0,
                                "clause": f"{sheet}!{v_blk['locator'].get('range', '')}",
                                "exact_text": pair_text,
                                "bbox": None,
                                "document_id": document_id,
                                "document_name": display_name,
                                "kind": "spreadsheet",
                                "locator": v_blk["locator"],
                            },
                            "ocr": False,
                            "conflict": False,
                        })

            if not is_boq_sheet or col_desc is None:
                continue

            desc_blk = cell_by_idx.get(col_desc)
            desc_text = str(desc_blk.get("raw_text") or "").strip() if desc_blk else ""
            if not desc_text:
                continue
            # Separate subtotals/grand totals from line items (4.2E)
            is_summary_row = bool(re.match(r"^(sub\s*total|grand\s*total|total)\b", desc_text, re.I))

            qty_blk = cell_by_idx.get(col_qty) if col_qty is not None else None
            unit_blk = cell_by_idx.get(col_unit) if col_unit is not None else None
            rate_blk = cell_by_idx.get(col_rate) if col_rate is not None else None
            total_blk = cell_by_idx.get(col_total) if col_total is not None else None
            lot_blk = cell_by_idx.get(col_lot) if col_lot is not None else None

            rate_dec = _parse_decimal_safe(rate_blk.get("typed_value")) if rate_blk else None
            total_dec = _parse_decimal_safe(total_blk.get("typed_value")) if total_blk else None
            qty_dec = _parse_decimal_safe(qty_blk.get("typed_value")) if qty_blk else None

            quote_blk = cell_by_idx.get(col_quote)
            quote = _parse_decimal_safe(quote_blk.get("typed_value")) if quote_blk else None
            item = desc_blk.get("display_text") or desc_text
            if (col_quote and col_code and not is_summary_row and qty_dec is None
                    and not (unit_blk or {}).get("raw_text") and not (cell_by_idx.get(col_code) or {}).get("raw_text")
                    and not (quote_blk or {}).get("raw_text") and rate_dec is None and total_dec is None):
                section = item.strip()
                continue
            price_status = None
            if col_quote and not is_summary_row:
                if quote is not None:
                    price_status = "quoted"
                elif (quote_blk or {}).get("raw_text"):
                    price_status = "unavailable"
                else:
                    price_status = "unquoted"
            boq_items.append({
                "line_id": f"{document_id}:{sheet}:r{r_num}",
                "document_id": document_id,
                "document_name": display_name,
                "sheet": sheet,
                "row": r_num,
                "is_summary_total": is_summary_row,
                "lot": str(lot_blk.get("raw_text") or "").strip() or None if lot_blk else None,
                "item_name": item.strip(),
                "section": section,
                "price_status": price_status,
                "quoted_rate_exact": str(quote) if quote is not None else None,
                "quote_locator": (quote_blk or {}).get("locator"),
                "source_rate_exact": str(rate_dec) if rate_dec is not None else None,
                "source_total_exact": str(total_dec) if total_dec is not None else None,
                "rate_hidden": bool((rate_blk or {}).get("column_hidden")),
                "quantity": float(qty_dec) if qty_dec is not None else None,
                "quantity_exact": str(qty_dec) if qty_dec is not None else None,
                "unit": str(unit_blk.get("display_text") or unit_blk.get("raw_text") or "").strip() or None if unit_blk else None,
                "estimated_rate_exact": str(rate_dec) if rate_dec is not None
                    and col_rate != col_quote and not rate_blk.get("column_hidden") else None,
                "total_exact": str(total_dec) if total_dec is not None
                    and price_status not in ("unquoted", "unavailable") else None,
                "total_has_formula": bool(total_blk and total_blk.get("has_formula")),
                "total_formula_text": total_blk.get("formula_text") if total_blk else None,
                "total_cache_unavailable": bool(
                    total_blk and total_blk.get("has_formula") and total_blk.get("typed_value") is None
                ),
                "source": {
                    "chunk_id": desc_blk["block_id"] if desc_blk else f"{document_id}:{sheet}:r{r_num}",
                    "page": 0,
                    "clause": f"{sheet}!R{r_num}",
                    "exact_text": desc_text,
                    "bbox": None,
                    "document_id": document_id,
                    "document_name": display_name,
                    "kind": "spreadsheet",
                    "locator": desc_blk["locator"] if desc_blk else {"sheet": sheet, "row": r_num},
                },
            })

    return {
        "blocks": blocks[:500],  # cap stored raw blocks in report JSON
        "evidence": evidence,
        "boq_items": boq_items,
        "review_notes": warnings,
        "unreadable_pages": [],
    }


_SCHEDULE_EMD = re.compile(
    r"\bSchedule\s+(\d{1,4})\b[^A-Za-z\d]{0,50}EMD\s+Amount\s*"
    r"(?:\(In\s+INR\)|in\s+INR)?\s*[:\-]?\s*(?:₹|Rs\.?)?\s*"
    r"(\d[\d,]*(?:\.\d+)?)(?![\d,.]|\s*(?:%|lakh|crore))", re.I)


def _schedule_deposits(pages):
    from tender_extraction.normalization import parse_inr_amount
    for page in pages:
        for m in _SCHEDULE_EMD.finditer(page["text"]):
            value = parse_inr_amount(m[2])
            if value is not None and value > 0:
                yield {"field": "emd_amount", "value": value, "lot": f"Schedule {m[1]}",
                       "ocr": bool(page.get("is_ocr")), "source": {
                           "page": page["page"], "exact_text": m[0]}}


def extract_document_package_data(
    file_path: Path,
    *,
    document_id: str,
    display_name: str,
    ingested_pages=None,
) -> dict[str, Any]:
    """Dispatch extraction for any supported non-PDF or PDF format."""
    suffix = Path(display_name).suffix.lower() or file_path.suffix.lower()
    if suffix == ".pdf":
        from tender_extraction.evidence import reconcile_pdf
        from tender_extraction.ingestion import ingest_document
        from tender_extraction.schemas import ExtractionResult

        pages = ingested_pages if ingested_pages is not None else ingest_document(str(file_path))
        unreadable_pages = [
            p["page"]
            for p in pages
            if p.get("page_mode") == "SCANNED_OR_PHOTO" and not (p.get("text") or "").strip()
        ]
        schedule_pages = []
        doc_result = reconcile_pdf(ExtractionResult(), pages, str(file_path), schedule_pages=schedule_pages).model_dump()
        scoped = list(_schedule_deposits(schedule_pages))
        if scoped:
            # Remove the redundant unscoped match only for the same source row.
            doc_result["evidence"] = [e for e in doc_result["evidence"] if not (
                e["field"] == "emd_amount" and any(
                    e["source"]["page"] == s["source"]["page"]
                    and e["source"]["exact_text"] in " ".join(s["source"]["exact_text"].split())
                    for s in scoped))]
            doc_result["evidence"].extend(scoped)
        return {
            "blocks": [
                {
                    "document_id": document_id,
                    "block_id": f"{document_id}:page:{p['page']}",
                    "kind": "pdf",
                    "locator": {"page": p["page"], "page_mode": p.get("page_mode")},
                    "raw_text": p.get("text") or "",
                    "schedule_retry": p.get("schedule_retry") or "",
                    "ocr_engine": p.get("ocr_engine"),
                    "method": "ocr" if p.get("is_ocr") else "native",
                    "ocr": bool(p.get("is_ocr")),
                    "warnings": [],
                }
                for p in pages
            ],
            "evidence": doc_result.get("evidence", []),
            "boq_items": doc_result.get("boq_items", []),
            "review_notes": doc_result.get("review_notes", []),
            "unreadable_pages": unreadable_pages,
        }

    if suffix in (".jpg", ".jpeg", ".png"):
        return _extract_image(file_path, document_id, display_name)

    if suffix == ".docx":
        return _extract_docx(file_path, document_id, display_name)

    if suffix in (".xlsx", ".xls", ".csv"):
        return _extract_spreadsheet(file_path, suffix, document_id, display_name)

    raise ValueError(f"Unsupported format: {suffix}")
