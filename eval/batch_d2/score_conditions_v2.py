"""Corrected Batch D2 reserve-condition scorer.

This scorer compares structured fields and source quotations. It deliberately
does not search serialized JSON for semantic evidence.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path


def norm(text: object) -> str:
    value = unicodedata.normalize("NFKC", str(text or ""))
    value = value.replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"[\t\n]+", " ", value)
    return " ".join(value.casefold().split())


def _source(row: dict) -> dict:
    source = row.get("source")
    return source if isinstance(source, dict) else {}


def cited(row: dict, page: int, pages: dict[int, str]) -> bool:
    source = _source(row)
    quote = norm(source.get("exact_text"))
    return bool(
        source.get("page") == page
        and quote
        and quote not in {"not_found", "n/a"}
        and quote in norm(pages.get(page, ""))
    )


def multi_cited(row: dict, pages: dict[int, str]) -> bool:
    sources = row.get("sources")
    if not isinstance(sources, list) or not sources:
        return cited(row, _source(row).get("page"), pages)
    for source in sources:
        if not isinstance(source, dict):
            return False
        page = source.get("page")
        quote = norm(source.get("exact_text"))
        if not isinstance(page, int) or not quote or quote not in norm(pages.get(page, "")):
            return False
    return True


def work_ok(row: dict, gold: dict, pages: dict[int, str]) -> bool:
    options = row.get("alternatives", [])
    if not isinstance(options, list):
        return False
    if not all(row.get(k) == gold[k] for k in (
        "operator", "subject", "applicability", "lookback_years",
        "includes_current_fy", "time_scope",
    )):
        return False
    if len(options) != len(gold["alternatives"]):
        return False
    normalized = sorted(
        (str(a.get("minimum_contracts")), str(a.get("minimum_value_pct")))
        for a in options
        if a.get("value_basis") == gold["value_basis"] and not a.get("aggregate")
    )
    expected = sorted((str(n), str(pct)) for n, pct in gold["alternatives"])
    return normalized == sorted(expected) and cited(row, gold["page"], pages)


def past_performance_ok(row: dict, page: int, percent: int, pages: dict[int, str]) -> bool:
    allowed_keys = {
        "category", "percentage_of_bid_quantity", "minimum_qualifying_years",
        "lookback_years", "lookback_basis", "subject", "product_scope",
        "qualifying_buyers", "supply_basis", "evidence_required",
        "verification_status", "source", "sources", "condition_text",
        "document_id", "operator", "applicability", "index", "page",
        "requirement_id", "document_name",
    }
    if any(key not in allowed_keys for key in row):
        return False
    if row.get("category") != "past_performance":
        return False
    if row.get("verification_status") != "source_verified":
        return False
    if str(row.get("percentage_of_bid_quantity")) != str(percent):
        return False
    if row.get("minimum_qualifying_years") != 1:
        return False
    if row.get("lookback_years") != 3:
        return False
    if row.get("lookback_basis") != "financial_years":
        return False
    if row.get("subject") not in {"bidder_or_oem", "bidder and oem"}:
        return False
    if row.get("product_scope") != "same_or_similar":
        return False
    if set(row.get("qualifying_buyers", [])) != {
        "central_government", "state_government", "psu",
    }:
        return False
    if row.get("supply_basis") != "cumulative_order_quantity_in_any_one_financial_year":
        return False
    if row.get("evidence_required") != "relevant_contracts":
        return False
    if not cited(row, page, pages) or not multi_cited(row, pages):
        return False

    source_text = " ".join(
        norm(source.get("exact_text"))
        for source in ([row.get("source")] + row.get("sources", []))
        if isinstance(source, dict)
    )
    escaped_percent = re.escape(str(percent))
    return bool(
        re.search(rf"(?<!\d){escaped_percent}\s*%\s*(?:of\s*)?(?:the\s*)?bid quantity", source_text)
        and re.search(r"\bbidder\b", source_text)
        and re.search(r"\boem\b", source_text)
        and re.search(r"same or similar", source_text)
        and re.search(r"central(?:\s*/\s*| and |, )?state", source_text)
        and re.search(r"\bpsu\b", source_text)
        and re.search(r"last three financial years|one of the last three financial years", source_text)
        and re.search(r"relevant contracts?", source_text)
        and re.search(r"cumulative.{0,100}one financial year", source_text)
    )


def score(report: dict, gold: dict, pages: dict[int, str]) -> tuple[dict, dict, int]:
    rules = report.get("eligibility_requirements", []) if isinstance(report, dict) else []
    exemptions = report.get("exemptions", []) if isinstance(report, dict) else []
    groups = [row for row in rules if isinstance(row, dict) and row.get("category") == "similar_work"]
    checks: dict[str, bool] = {}
    flags: dict[str, bool] = {}

    if "work" in gold:
        checks["similar_work"] = len(groups) == 1 and work_ok(groups[0], gold["work"], pages)
    if "performance" in gold:
        page, percent = gold["performance"]
        checks["past_performance"] = any(
            past_performance_ok(row, page, percent, pages)
            for row in rules
        )
    if "emd_page" in gold:
        page = gold["emd_page"]
        entries = [
            row for row in exemptions
            if isinstance(row, dict)
            and row.get("beneficiary") == "mse"
            and "emd" in row.get("requirements", [])
            and cited(row, page, pages)
        ]
        checks["conditional_emd"] = any(
            row.get("status") == "conditional"
            and row.get("required_proof")
            and "traders" in row.get("exclusions", [])
            and "manufacturer" in norm(row.get("source", {}).get("exact_text"))
            and "service provider" in norm(row.get("source", {}).get("exact_text"))
            for row in entries
        )
    for who in ("mse", "startup"):
        label = gold[who]
        entries = [
            row for row in exemptions
            if isinstance(row, dict)
            and row.get("kind") == "table"
            and row.get("beneficiary") == who
        ]
        keys = label if isinstance(label, dict) else ["experience", "turnover"]
        for key in keys:
            matches = [row for row in entries if key in row.get("requirements", [])]
            allowed = {"not_allowed"} if label == "no" else {"allowed", "conditional"}
            flags[f"{who}_{key}"] = len(matches) == 1 and matches[0].get("status") in allowed
        if isinstance(label, dict):
            fields = {
                "experience": "reduced_experience_years",
                "turnover": "reduced_turnover_inr",
            }
            checks[f"partial_{who}"] = any(
                row.get("status") == "conditional"
                and row.get("relaxation") == "partial"
                and cited(row, 1, pages)
                and set(row.get("requirements", [])) == set(label)
                and all(str(row.get(fields[key])) == str(value) for key, value in label.items())
                for row in entries
            )
    return checks, flags, len(groups)
