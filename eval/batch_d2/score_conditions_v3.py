"""Strict Batch D2.2 past-performance and complex-condition scorer."""
from __future__ import annotations

from .score_conditions_v2 import (
    cited,
    norm,
    multi_cited,
    work_ok,
    score as score_v2,
)


def supplier_relationship(row: dict) -> str:
    subject = str(row.get("subject") or "").casefold()
    explicit = str(row.get("supplier_relationship") or row.get("relationship") or "").upper()
    if explicit in {"OR", "AND", "AND_OR"}:
        return explicit
    text = " ".join(
        norm(source)
        for source in (
            row.get("condition_text"),
            row.get("source", {}).get("exact_text") if isinstance(row.get("source"), dict) else "",
        )
    )
    if subject in {"bidder_and_oem", "bidder and oem"}:
        return "AND"
    if subject not in {"bidder_or_oem", "bidder or oem"}:
        return "UNKNOWN"
    if (
        "both the bidder and" in text
        or "bidder and its oem" in text
        or "bidder and oem" in text
        or "bidder and their oem" in text
    ):
        return "AND"
    if (
        "bidder or its oem" in text
        or "bidder or oem" in text
        or "either the bidder or" in text
        or "either bidder or" in text
    ):
        return "OR"
    return "UNKNOWN"


def past_performance_ok(row: dict, page: int, percent: int, pages: dict[int, str]) -> bool:
    if row.get("category") != "past_performance":
        return False
    if row.get("verification_status") != "source_verified":
        return False
    if supplier_relationship(row) != "OR":
        return False
    if str(row.get("percentage_of_bid_quantity")) != str(percent):
        return False
    if row.get("minimum_qualifying_years") != 1:
        return False
    if row.get("lookback_years") != 3:
        return False
    if row.get("lookback_basis") != "financial_years":
        return False
    if row.get("product_scope") != "same_or_similar":
        return False
    if set(row.get("qualifying_buyers", [])) != {
        "central_government",
        "state_government",
        "psu",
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
    return bool(
        f"{percent}% of bid quantity" in source_text
        and "bidder" in source_text
        and "oem" in source_text
        and "same or similar" in source_text
        and "central / state govt organization" in source_text
        and "psu" in source_text
        and "last three financial years" in source_text
        and "relevant contracts" in source_text
        and "cumulative order quantity in any one financial year" in source_text
    )


def score(report: dict, gold: dict, pages: dict[int, str]) -> tuple[dict, dict, int]:
    checks, flags, groups = score_v2(report, gold, pages)
    rules = report.get("eligibility_requirements", []) if isinstance(report, dict) else []
    if "performance" in gold:
        page, percent = gold["performance"]
        checks["past_performance"] = any(
            past_performance_ok(row, page, percent, pages)
            for row in rules
        )
    return checks, flags, groups
