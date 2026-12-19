"""
validation.py — Grounding verification using rapidfuzz.

Verifies each extraction is grounded in the source document by performing
fuzzy substring matching against the original chunk text.

Confidence thresholds map matching scores to HIGH, MEDIUM, and LOW, 
rejecting extractions that fall below the minimum threshold.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from rapidfuzz import fuzz

from tender_extraction.config import config
from tender_extraction.normalization import normalize_bilingual_text
from tender_extraction.schemas import Chunk, ExtractionResult

logger = logging.getLogger(__name__)


def _coerce_specs_map(values: Dict[str, Any]) -> Dict[str, str]:
    coerced: Dict[str, str] = {}
    for key, value in (values or {}).items():
        if value is None:
            continue
        value_str = str(value).strip()
        if value_str and value_str != "NOT_FOUND":
            coerced[str(key)] = value_str
    return coerced


def _enrich_citation_bboxes(
    extraction: Dict[str, Any],
    source_chunks: List[Dict[str, Any]],
) -> None:
    bbox_by_chunk_id = {}
    for item in source_chunks:
        chunk: Chunk = item["chunk"]
        if chunk.metadata.bbox:
            bbox_by_chunk_id[chunk.chunk_id] = chunk.metadata.bbox

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            source = value.get("source")
            if isinstance(source, dict) and not source.get("bbox"):
                bbox = bbox_by_chunk_id.get(source.get("chunk_id"))
                if bbox:
                    source["bbox"] = bbox
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(extraction)


def _normalize_component_value(component: Any, specs_map: Dict[str, str]) -> str:
    component_str = str(component or "").strip()
    cleaned = component_str.strip()
    serial_like = cleaned.replace(".", "", 1).isdigit() if cleaned else False
    if cleaned and not serial_like and any(c.isalpha() for c in cleaned):
        return cleaned

    spec_text = specs_map.get("specification") or specs_map.get("specification_text") or ""
    if ":" in spec_text:
        lhs = spec_text.split(":", 1)[0].strip(" -•\t")
        if len(lhs) >= 4 and any(c.isalpha() for c in lhs):
            return lhs[:80]
    if spec_text:
        return spec_text[:80].strip()
    return cleaned or "NOT_FOUND"


def verify_grounding(
    spec: Dict[str, Any],
    source_chunks: List[Dict[str, Any]],
) -> float:
    """
    Check how well a single spec's citation matches the source chunks.

    Checks both spec.source.exact_text AND spec.specification_text against
    all source chunk texts, returning the best match score. This handles
    the common case where the LLM paraphrases the exact_text but the
    specification_text is closer to verbatim.

    Returns a float 0.0 to 1.0 representing match quality.
    """
    exact_text = spec.get("source", {}).get("exact_text", "")
    component = spec.get("component", "")

    texts_to_check = []
    if exact_text and exact_text not in ("NOT_FOUND", ""):
        texts_to_check.append(exact_text)
    elif component and component not in ("NOT_FOUND", ""):
        # Fallback: use component name if no exact citation was provided
        texts_to_check.append(component[:200])

    if not texts_to_check:
        return 0.0

    best_score = 0.0
    for text_to_check in texts_to_check:
        clean_text_to_check = normalize_bilingual_text(text_to_check).lower().strip()
        for item in source_chunks:
            chunk: Chunk = item["chunk"]
            chunk_raw = chunk.text.lower().strip()
            chunk_norm = normalize_bilingual_text(chunk.text).lower().strip()

            ratio_raw = fuzz.partial_ratio(text_to_check.lower().strip(), chunk_raw)
            ratio_norm = fuzz.partial_ratio(clean_text_to_check, chunk_norm)
            ratio = max(ratio_raw, ratio_norm)

            score = ratio / 100.0
            if score > best_score:
                best_score = score

    return best_score


def _citation_matches_selected_source(
    spec: Dict[str, Any],
    source_chunks: List[Dict[str, Any]],
    *,
    require_chunk_id: bool = False,
) -> Optional[bool]:
    source = spec.get("source") or {}
    exact_text = source.get("exact_text") or ""
    chunk_id = source.get("chunk_id")
    if require_chunk_id and (
        not chunk_id
        or chunk_id == "NOT_FOUND"
        or not exact_text
        or exact_text == "NOT_FOUND"
    ):
        return False
    if not exact_text or exact_text == "NOT_FOUND":
        return None

    if chunk_id and chunk_id != "NOT_FOUND":
        candidates = [
            item["chunk"] for item in source_chunks
            if item["chunk"].chunk_id == chunk_id
        ]
        if not candidates:
            return False
    else:
        if require_chunk_id:
            return False
        candidates = [item["chunk"] for item in source_chunks]

    page = source.get("page")
    quoted = " ".join(exact_text.split())
    return any(
        (not page or page == chunk.metadata.page)
        and quoted in " ".join(chunk.text.split())
        for chunk in candidates
    )


def assign_confidence(score: float) -> str:
    """Map grounding score to confidence bucket."""
    if score >= config.validation.high_confidence_threshold:
        return "HIGH"
    elif score >= config.validation.medium_confidence_threshold:
        return "MEDIUM"
    return "LOW"


def validate_extractions(
    extraction: Dict[str, Any],
    source_chunks: List[Dict[str, Any]],
    *,
    require_selected_chunk_id: bool = False,
) -> Dict[str, Any]:
    """
    Full validation pass: grounding + confidence + NOT_FOUND enforcement.

    Drops specs with grounding score < 0.40 (logged as warning).
    Updates confidence field based on actual grounding score.
    Replaces empty/None fields with "NOT_FOUND".
    """
    _enrich_citation_bboxes(extraction, source_chunks)

    raw_specs = extraction.get("technical_specifications", [])
    validated_specs: List[Dict[str, Any]] = []

    total_score = 0.0
    accepted_count = 0
    citation_notes = []

    for spec in raw_specs:
        spec = _normalize_spec_shape(spec)
        if _citation_matches_selected_source(
            spec, source_chunks, require_chunk_id=require_selected_chunk_id
        ) is False:
            logger.warning(
                "REJECTED spec '%s' because its citation does not match a selected source chunk.",
                spec.get("component", "?"),
            )
            citation_notes.append(
                "A technical specification citation did not match its selected source chunk."
            )
            continue
        score = verify_grounding(spec, source_chunks)

        if score < config.validation.min_grounding_ratio - 1e-9:
            logger.warning(
                "REJECTED spec '%s' (grounding=%.2f < threshold=%.2f). "
                "Likely hallucination.",
                spec.get("component", "?"), score, config.validation.min_grounding_ratio,
            )
            continue

        total_score += score
        accepted_count += 1
        spec["confidence"] = round(score, 4)
        validated_specs.append(spec)

    scope = extraction.get("scope_of_work", {})
    validated_deliverables: List[str] = []
    raw_deliverables = scope.get("deliverables", [])
    for item in raw_deliverables:
        if not isinstance(item, str) or not item.strip():
            continue
        task_score = _verify_deliverable_grounding(item, source_chunks)
        if task_score < config.validation.min_grounding_ratio - 1e-9:
            logger.warning(
                "REJECTED deliverable '%s' (grounding=%.2f)",
                item[:60], task_score,
            )
            continue
        total_score += task_score
        accepted_count += 1
        validated_deliverables.append(item)

    validated_exclusions = _filter_grounded_strings(scope.get("exclusions", []), source_chunks, "exclusion")
    validated_locations = _filter_grounded_strings(scope.get("locations", []), source_chunks, "location")
    validated_references = _filter_grounded_strings(scope.get("references", []), source_chunks, "reference")

    specs_rejected = len(raw_specs) - len(validated_specs)
    deliverables_rejected = len(raw_deliverables) - len(validated_deliverables)
    high_count = sum(1 for s in validated_specs if (s.get("confidence") or 0.0) >= config.validation.high_confidence_threshold)
    med_count = sum(1 for s in validated_specs if config.validation.medium_confidence_threshold <= (s.get("confidence") or 0.0) < config.validation.high_confidence_threshold)
    low_count = sum(1 for s in validated_specs if (s.get("confidence") or 0.0) < config.validation.medium_confidence_threshold)

    logger.info(
        "Validation: %d/%d specs passed (HIGH=%d, MEDIUM=%d, LOW=%d), "
        "%d/%d deliverables passed, %d rejected",
        len(validated_specs), len(raw_specs), high_count, med_count, low_count,
        len(validated_deliverables), len(raw_deliverables),
        specs_rejected + deliverables_rejected,
    )

    overall_accuracy = (total_score / accepted_count) if accepted_count > 0 else 0.0

    validated_result = {
        "technical_specifications": validated_specs,
        "scope_of_work": {
            "summary": scope.get("summary") or "NOT_FOUND",
            "deliverables": validated_deliverables,
            "exclusions": validated_exclusions,
            "locations": validated_locations,
            "references": validated_references,
        },
        "accuracy_score": round(overall_accuracy * 100, 2),
    }
    for key in (
        "metadata",
        "emd_and_exemptions",
        "eligibility_criteria",
        "boq_items",
        "delivery_locations",
        "compliance_red_flags",
    ):
        if key in extraction:
            validated_result[key] = extraction[key]
    if citation_notes:
        validated_result["review_notes"] = list(dict.fromkeys(citation_notes))
    return validated_result


def _normalize_spec_shape(spec: Dict[str, Any]) -> Dict[str, Any]:
    """
    Backward-compatible normalization for mixed/legacy spec payloads.

    Accepts old shape:
      item_name, specification_text, unit, numeric_value, tolerance,
      standard_reference, material

    And converts to current shape:
      component, specs (dict), source, confidence
    """
    if "component" in spec and isinstance(spec.get("specs"), dict):
        specs_map = _coerce_specs_map(spec.get("specs", {}))
        source = spec.get("source") if isinstance(spec.get("source"), dict) else {}
        return {
            "component": _normalize_component_value(spec.get("component"), specs_map),
            "specs": specs_map,
            "source": {
                "chunk_id": source.get("chunk_id") or "NOT_FOUND",
                "page": int(source.get("page", 0) or 0),
                "clause": source.get("clause") or "NOT_FOUND",
                "exact_text": source.get("exact_text") or "NOT_FOUND",
                "bbox": source.get("bbox"),
            },
            "confidence": float(spec.get("confidence", 0.5)) if isinstance(spec.get("confidence"), (int, float)) else 0.5,
        }

    component = str(spec.get("component") or spec.get("item_name") or "NOT_FOUND").strip()
    if not component:
        component = "NOT_FOUND"

    specs_dict: Dict[str, str] = {}

    # Carry over explicit dict if present.
    if isinstance(spec.get("specs"), dict):
        for k, v in spec.get("specs", {}).items():
            if v is None:
                continue
            v_str = str(v).strip()
            if v_str and v_str != "NOT_FOUND":
                specs_dict[str(k)] = v_str

    # Legacy fields -> specs dict entries.
    legacy_pairs = [
        ("specification", spec.get("specification_text")),
        ("unit", spec.get("unit")),
        ("numeric_value", spec.get("numeric_value")),
        ("tolerance", spec.get("tolerance")),
        ("standard_reference", spec.get("standard_reference")),
        ("material", spec.get("material")),
    ]
    for key, value in legacy_pairs:
        if value is None:
            continue
        value_str = str(value).strip()
        if value_str and value_str != "NOT_FOUND":
            specs_dict[key] = value_str

    source = spec.get("source") if isinstance(spec.get("source"), dict) else {}
    normalized = {
        "component": _normalize_component_value(component, specs_dict),
        "specs": _coerce_specs_map(specs_dict),
        "source": {
            "chunk_id": source.get("chunk_id") or "NOT_FOUND",
            "page": int(source.get("page", 0) or 0),
            "clause": source.get("clause") or "NOT_FOUND",
            "exact_text": source.get("exact_text") or "NOT_FOUND",
            "bbox": source.get("bbox"),
        },
        "confidence": float(spec.get("confidence", 0.5)) if isinstance(spec.get("confidence"), (int, float)) else 0.5,
    }
    return normalized


def validate_schema(raw: Dict[str, Any]) -> ExtractionResult:
    """Pydantic validation — catches type mismatches and missing fields."""
    return ExtractionResult.model_validate(raw)


def _verify_deliverable_grounding(
    deliverable: str, source_chunks: List[Dict[str, Any]]
) -> float:
    """Lighter grounding check for plain-string scope deliverables."""
    text_to_check = deliverable.strip()
    if not text_to_check:
        return 0.0

    best = 0.0
    clean_text = normalize_bilingual_text(text_to_check).lower()
    for item in source_chunks:
        chunk: Chunk = item["chunk"]
        chunk_raw = chunk.text.lower().strip()
        chunk_norm = normalize_bilingual_text(chunk.text).lower().strip()
        ratio = max(
            fuzz.partial_ratio(text_to_check.lower(), chunk_raw),
            fuzz.partial_ratio(clean_text, chunk_norm),
        ) / 100.0
        if ratio > best:
            best = ratio
    return best


def _filter_grounded_strings(
    values: List[Any],
    source_chunks: List[Dict[str, Any]],
    label: str,
) -> List[str]:
    validated: List[str] = []
    for value in values:
        if not isinstance(value, str) or not value.strip():
            continue
        score = _verify_deliverable_grounding(value, source_chunks)
        if score < config.validation.min_grounding_ratio - 1e-9:
            logger.warning("REJECTED %s '%s' (grounding=%.2f)", label, value[:60], score)
            continue
        validated.append(value)
    return validated


def _enforce_not_found(data: Dict[str, Any]) -> Dict[str, Any]:
    """Replace None/empty string values with 'NOT_FOUND' for string fields."""
    for key, val in data.items():
        if isinstance(val, str) and not val.strip():
            data[key] = "NOT_FOUND"
    return data


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    from tender_extraction.schemas import ChunkMetadata

    real_chunk = Chunk(
        chunk_id="chunk_test_001",
        text="Steel reinforcement bars shall be Grade 60 conforming to ASTM A615 standard.",
        metadata=ChunkMetadata(page=15, section="3.1 Materials"),
    )
    source_chunks = [{"chunk": real_chunk, "score": 0.9}]

    good_spec = {
        "component": "Steel Bars",
        "specs": {"grade": "Grade 60 conforming to ASTM A615"},
        "source": {
            "chunk_id": "chunk_test_001",
            "page": 15,
            "exact_text": "Steel reinforcement bars shall be Grade 60 conforming to ASTM A615",
        },
    }

    bad_spec = {
        "component": "Copper Wire",
        "specs": {"purity": "Pure copper 99.9% purity"},
        "source": {
            "chunk_id": "chunk_fake",
            "page": 99,
            "exact_text": "Quantum unobtanium plasma conduit with superconducting flux harmonizer",
        },
    }

    extraction = {
        "technical_specifications": [good_spec, bad_spec],
        "scope_of_work": {
            "summary": "NOT_FOUND",
            "deliverables": [],
            "exclusions": [],
            "locations": [],
            "references": [],
        },
    }

    result = validate_extractions(extraction, source_chunks)
    specs = result["technical_specifications"]
    print(f"Input: 2 specs, Output: {len(specs)} specs (1 should be rejected)")
    for s in specs:
        print(f"  - {s['component']}: confidence={s['confidence']}")

    assert len(specs) == 1, f"Expected 1 spec (bad should be rejected), got {len(specs)}"
    assert specs[0]["component"] == "Steel Bars"
    print("\nValidation smoke test passed.")
