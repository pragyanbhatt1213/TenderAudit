"""Structured comparison of an original tender and its corrigendum."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

from tender_extraction.schemas import ExtractionResult


_SEVERITY_ORDER = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}


def _as_dict(result: ExtractionResult | Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(result, ExtractionResult):
        return result.model_dump()
    return result


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _clean(item)
            for key, item in value.items()
            if key != "source" and item is not None
        }
    if isinstance(value, list):
        return [_clean(item) for item in value]
    return value


def _sources(value: Any) -> Iterable[Dict[str, Any]]:
    if isinstance(value, dict):
        source = value.get("source")
        if isinstance(source, dict) and source.get("exact_text") not in (None, "", "NOT_FOUND"):
            yield source
        for item in value.values():
            yield from _sources(item)
    elif isinstance(value, list):
        for item in value:
            yield from _sources(item)


def _citation(
    source: Optional[Dict[str, Any]],
    all_sources: List[Dict[str, Any]],
    new_value: Any,
) -> Dict[str, Any]:
    candidates = ([source] if isinstance(source, dict) else []) + all_sources
    value_text = str(new_value).casefold() if new_value is not None else ""
    for candidate in candidates:
        exact_text = str(candidate.get("exact_text") or "")
        if exact_text and value_text and value_text in exact_text.casefold():
            return _citation_payload(candidate)
    if candidates:
        return _citation_payload(candidates[0])
    return {"page": 0, "exact_text": "NOT_FOUND"}


def _citation_payload(source: Dict[str, Any]) -> Dict[str, Any]:
    citation = {
        "page": int(source.get("page") or 0),
        "exact_text": source.get("exact_text") or "NOT_FOUND",
    }
    bbox = source.get("bbox")
    if isinstance(bbox, list) and len(bbox) == 4:
        citation["bbox"] = bbox
    return citation


def _display(value: Any) -> str:
    if value is None:
        return "not specified"
    text = value if isinstance(value, str) else str(value)
    return text if len(text) <= 100 else f"{text[:97]}..."


def _identity(item: Dict[str, Any], fields: Tuple[str, ...], fallback: int) -> str:
    values = [
        str(item.get(field) or "").strip().casefold()
        for field in fields
    ]
    identity = "|".join(value for value in values if value)
    return identity or str(fallback)


def _impact_severity(category: str, field: str, item: Optional[Dict[str, Any]] = None) -> str:
    if category == "compliance_red_flags" and item:
        severity = str(item.get("severity", "")).upper()
        if severity in _SEVERITY_ORDER:
            return severity
    if category in {"metadata", "emd_and_exemptions", "eligibility_criteria", "boq_items", "technical_specifications"}:
        if field in {"bid_validity_days", "option_clause_pct", "unit", "category"}:
            return "MEDIUM"
        return "HIGH"
    if category == "delivery_locations":
        return "HIGH" if field in {"state", "quantity"} else "MEDIUM"
    return "LOW"


def _delta(
    deltas: List[Dict[str, Any]],
    all_sources: List[Dict[str, Any]],
    *,
    field_path: str,
    category: str,
    old_value: Any,
    new_value: Any,
    source: Optional[Dict[str, Any]],
    severity: str,
) -> None:
    if old_value == new_value:
        return
    if old_value is None:
        change_type = "ADDED"
    elif new_value is None:
        change_type = "REMOVED"
    else:
        change_type = "MODIFIED"
    clean_old = _clean(old_value)
    clean_new = _clean(new_value)
    deltas.append({
        "field_path": field_path,
        "category": category,
        "change_type": change_type,
        "old_value": clean_old,
        "new_value": clean_new,
        "impact_severity": severity,
        "citation": _citation(source, all_sources, clean_new),
        "summary": (
            f"{field_path} changed from {_display(clean_old)} to {_display(clean_new)}."
        ),
    })


def _compare_fields(
    deltas: List[Dict[str, Any]],
    all_sources: List[Dict[str, Any]],
    *,
    base: Dict[str, Any],
    revised: Dict[str, Any],
    fields: Iterable[str],
    category: str,
    source: Optional[Dict[str, Any]],
) -> None:
    for field in fields:
        old_value = base.get(field)
        new_value = revised.get(field)
        _delta(
            deltas,
            all_sources,
            field_path=f"{category}.{field}",
            category=category,
            old_value=old_value,
            new_value=new_value,
            source=revised.get("source") or source,
            severity=_impact_severity(category, field),
        )


def _compare_certifications(
    deltas: List[Dict[str, Any]],
    all_sources: List[Dict[str, Any]],
    base: Dict[str, Any],
    revised: Dict[str, Any],
) -> None:
    old_values = {str(value) for value in (base.get("required_certifications") or [])}
    new_values = {str(value) for value in (revised.get("required_certifications") or [])}
    source = revised.get("source")
    for value in sorted(new_values - old_values):
        _delta(
            deltas, all_sources,
            field_path="eligibility_criteria.required_certifications",
            category="eligibility_criteria",
            old_value=None,
            new_value=value,
            source=source,
            severity="HIGH",
        )
    for value in sorted(old_values - new_values):
        _delta(
            deltas, all_sources,
            field_path="eligibility_criteria.required_certifications",
            category="eligibility_criteria",
            old_value=value,
            new_value=None,
            source=source,
            severity="HIGH",
        )


def _compare_items(
    deltas: List[Dict[str, Any]],
    all_sources: List[Dict[str, Any]],
    base_items: Any,
    revised_items: Any,
    *,
    category: str,
    identity_fields: Tuple[str, ...],
    compare_fields: Tuple[str, ...],
    severity: str,
    compare_specs: bool = False,
) -> None:
    old_items = [item for item in base_items or [] if isinstance(item, dict)]
    new_items = [item for item in revised_items or [] if isinstance(item, dict)]
    unmatched_new = list(enumerate(new_items))

    for old_index, old_item in enumerate(old_items):
        key = _identity(old_item, identity_fields, old_index)
        match = next(
            (
                pair for pair in unmatched_new
                if _identity(pair[1], identity_fields, pair[0]) == key
            ),
            None,
        )
        field_path = f"{category}[{key}]"
        if match is None:
            _delta(
                deltas, all_sources,
                field_path=field_path,
                category=category,
                old_value=old_item,
                new_value=None,
                source=None,
                severity=severity,
            )
            continue

        new_index, new_item = match
        unmatched_new.remove(match)
        for field in compare_fields:
            field_severity = _impact_severity(category, field, new_item)
            _delta(
                deltas, all_sources,
                field_path=f"{field_path}.{field}",
                category=category,
                old_value=old_item.get(field),
                new_value=new_item.get(field),
                source=new_item.get("source"),
                severity=field_severity,
            )
        if compare_specs:
            old_specs = old_item.get("key_specs") or old_item.get("specs") or {}
            new_specs = new_item.get("key_specs") or new_item.get("specs") or {}
            for key_spec in sorted(set(old_specs) | set(new_specs)):
                _delta(
                    deltas, all_sources,
                    field_path=f"{field_path}.specs.{key_spec}",
                    category=category,
                    old_value=old_specs.get(key_spec),
                    new_value=new_specs.get(key_spec),
                    source=new_item.get("source"),
                    severity=severity,
                )

    for new_index, new_item in unmatched_new:
        key = _identity(new_item, identity_fields, new_index)
        _delta(
            deltas, all_sources,
            field_path=f"{category}[{key}]",
            category=category,
            old_value=None,
            new_value=new_item,
            source=new_item.get("source"),
            severity=severity,
        )


def diff_corrigendum(
    base_result: ExtractionResult | Dict[str, Any],
    corrigendum_result: ExtractionResult | Dict[str, Any],
) -> Dict[str, Any]:
    """Compare supported procurement fields and cite evidence from the amendment."""
    base = _as_dict(base_result)
    revised = _as_dict(corrigendum_result)
    all_sources = list(_sources(revised))
    deltas: List[Dict[str, Any]] = []

    for category, fields in (
        ("metadata", ("submission_deadline", "bid_opening_date", "bid_validity_days")),
        ("emd_and_exemptions", (
            "emd_amount", "mse_exemption_allowed", "startup_exemption_allowed",
            "mse_exemption_status", "startup_exemption_status",
        )),
        ("eligibility_criteria", (
            "min_avg_annual_turnover", "min_experience_years",
            "mse_turnover_relaxation_status", "mse_experience_relaxation_status",
        )),
    ):
        _compare_fields(
            deltas,
            all_sources,
            base=base.get(category) or {},
            revised=revised.get(category) or {},
            fields=fields,
            category=category,
            source=(revised.get(category) or {}).get("source"),
        )

    _compare_certifications(
        deltas,
        all_sources,
        base.get("eligibility_criteria") or {},
        revised.get("eligibility_criteria") or {},
    )
    _compare_items(
        deltas, all_sources,
        base.get("boq_items"), revised.get("boq_items"),
        category="boq_items",
        identity_fields=("item_name", "category"),
        compare_fields=("quantity", "unit", "delivery_timeline_days", "option_clause_pct"),
        severity="HIGH",
        compare_specs=True,
    )
    _compare_items(
        deltas, all_sources,
        base.get("delivery_locations"), revised.get("delivery_locations"),
        category="delivery_locations",
        identity_fields=("location_name", "city", "district", "state"),
        compare_fields=("quantity",),
        severity="MEDIUM",
    )
    _compare_items(
        deltas, all_sources,
        base.get("compliance_red_flags"), revised.get("compliance_red_flags"),
        category="compliance_red_flags",
        identity_fields=("clause_title",),
        compare_fields=("severity", "description"),
        severity="HIGH",
    )
    _compare_items(
        deltas, all_sources,
        base.get("technical_specifications"), revised.get("technical_specifications"),
        category="technical_specifications",
        identity_fields=("component",),
        compare_fields=(),
        severity="HIGH",
        compare_specs=True,
    )

    counts = {
        severity.lower(): sum(
            1 for delta in deltas if delta["impact_severity"] == severity
        )
        for severity in ("HIGH", "MEDIUM", "LOW")
    }
    if deltas:
        summary = (
            f"Detected {len(deltas)} amendment change(s): "
            f"{counts['high']} high, {counts['medium']} medium, and {counts['low']} low impact."
        )
    else:
        summary = "No changes were detected in the compared tender fields."

    return {"summary": summary, "deltas": deltas}
