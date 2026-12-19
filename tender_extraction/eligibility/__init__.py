"""Structured complex-eligibility extraction package (Batch C).

Public entry point: :func:`extract_structured_requirements`.

The extractor is deterministic and offline: regex-and-clause based, with no
language-model calls.  Every requirement keeps its original verbatim clause
text and page locator.
"""
from __future__ import annotations

from typing import Any, Optional

from .clauses import segment_pages  # noqa: F401
from .checklist import extract_checklist
from .exemptions import exemption_status, extract_exemptions  # noqa: F401
from .experience import (
    extract_past_performance_requirements,
    extract_similar_work_requirements,
)
from .financial import classify_turnover, financial_years, to_inr  # noqa: F401


def _verify_source_citations(rows, page_texts: dict[int, str]) -> list[str]:
    notes = []
    for row in rows:
        citations = row.get("sources") or [row.get("source", {})]
        for citation in citations:
            try:
                page = int(citation.get("page"))
            except (TypeError, ValueError):
                page = None
            source_text = citation.get("exact_text") or ""
            page_text = page_texts.get(page) if page is not None else None
            if not source_text or page_text is None or " ".join(source_text.split()) not in " ".join(page_text.split()):
                row["verification_status"] = "review_required"
                notes.append(
                    f"Page citation could not be verified for {row.get('category', 'requirement')}."
                )
                break
    return list(dict.fromkeys(notes))


def extract_structured_requirements(
    pages: list[dict],
    *,
    document_id: str,
) -> dict[str, list[dict[str, Any]]]:
    """Run clause segmentation and all structured extractors over one document.

    ``pages`` follows the ingestion contract: each item carries ``page`` and
    ``text`` (raw page text, OCR or native).  Returns three lists:
    ``eligibility_requirements``, ``exemptions``, ``checklist``.
    """
    clauses = segment_pages(pages, document_id=document_id)
    page_texts: dict[int, str] = {}
    for item in pages:
        try:
            page_no = int(item.get("page") or 1)
        except (TypeError, ValueError):
            continue
        page_texts[page_no] = item.get("text") or item.get("raw_text") or ""

    requirements, notes = extract_similar_work_requirements(
        clauses, document_id=document_id, full_text_by_page=page_texts
    )
    requirements.extend(
        extract_past_performance_requirements(pages, document_id=document_id)
    )
    exemptions = extract_exemptions(
        clauses, document_id=document_id, full_text_by_page=page_texts
    )
    checklist = extract_checklist(
        clauses, document_id=document_id, full_text_by_page=page_texts
    )

    from .financial import turnover_rows
    requirements.extend(turnover_rows(clauses, document_id))
    requirements = _consolidate(requirements)
    from .financial import amount_disagreements
    for p, raw in page_texts.items():
        for mismatch in amount_disagreements(raw):
            notes.append(f"Page {p} — verify conflicting numeric and written amounts in {mismatch}")
    methods = {p["page"]: "ocr" if p.get("is_ocr") else "native" for p in pages}
    for row in requirements + exemptions + checklist:
        for src in [row["source"], *row.get("sources", [])]:
            src["method"] = methods.get(src["page"], "unknown")
    notes.extend(
        _verify_source_citations(requirements + exemptions + checklist, page_texts)
    )
    return {"eligibility_requirements": requirements, "exemptions": exemptions,
            "checklist": checklist, "review_notes": notes}


def _consolidate(rows):
    """Keep distinct gates separate and preserve all supporting page references."""
    import json
    import re
    grouped = {}
    for row in rows:
        src = row["source"]
        lot = re.search(r"\blot\s*[-:#]?\s*\d+", src["exact_text"], re.I)
        if lot:
            row["lot"] = lot[0]
        key = json.dumps({k:v for k,v in row.items() if k not in
                          {"source", "sources", "requirement_id"}}, sort_keys=True)
        if key not in grouped:
            row.setdefault("sources", [src])
            grouped[key] = row
        else:
            grouped[key]["sources"].extend(row.get("sources", [src]))
    values = list(grouped.values())
    for row in values:
        if row["category"] != "similar_work" or row["operator"] != "SINGLE":
            continue
        if any(g["operator"] == "OR" and row["alternatives"][0] in g["alternatives"]
               and row.get("lookback_years") == g.get("lookback_years") for g in values):
            row["verification_status"] = "review_required"
            row["applicability"] = "ambiguous"
    return values
