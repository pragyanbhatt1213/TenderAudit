"""Structured requirement composition for complex eligibility clauses."""
from __future__ import annotations

from typing import Any, Optional

_VERIFICATION_DEFAULT = "source_verified"


def build_requirement(
    *,
    category: str,
    document_id: str,
    page: int,
    exact_text: str,
    index: int,
    operator: str = "OR",
    subject: str = "bidder",
    applicability: str = "mandatory",
    alternatives: Optional[list[dict[str, Any]]] = None,
    lookback_years: Optional[int] = None,
    turnover_basis: Optional[str] = None,
    amount_exact: Optional[str] = None,
    financial_years: Optional[list[str]] = None,
    verification_status: str = _VERIFICATION_DEFAULT,
) -> dict[str, Any]:
    """Build one structured requirement record.

    Alternatives carry independent value thresholds; ordering between them is
    not meaningful for equality comparisons (the evaluator treats alternative
    sets as unordered).
    """
    requirement: dict[str, Any] = {
        "requirement_id": f"{document_id}:{category}:{index}",
        "category": category,
        "operator": operator,
        "subject": subject,
        "applicability": applicability,
        "source": {
            "document_id": document_id,
            "page": page,
            "exact_text": exact_text,
        },
        "verification_status": verification_status,
    }
    if alternatives is not None:
        requirement["alternatives"] = alternatives
    if lookback_years is not None:
        requirement["lookback_years"] = lookback_years
    if turnover_basis is not None:
        requirement["turnover_basis"] = turnover_basis
    if amount_exact is not None:
        requirement["amount_exact"] = amount_exact
    if financial_years:
        requirement["financial_years"] = financial_years
    return requirement


def alternatives_match(
    predicted: Optional[list[dict[str, Any]]],
    expected: Optional[list[dict[str, Any]]],
) -> bool:
    """Order-insensitive structural equality between alternative lists."""
    if predicted is None or expected is None:
        return predicted == expected
    def key(alt: dict[str, Any]) -> tuple:
        return (
            alt.get("minimum_contracts"),
            alt.get("minimum_value_each_inr"),
            alt.get("minimum_value_pct"),
            alt.get("minimum_total_inr"), alt.get("value_basis"),
            bool(alt.get("aggregate")),
        )
    try:
        return sorted(map(key, predicted)) == sorted(map(key, expected))
    except TypeError:
        return False
