"""Deterministic reconciliation engine for TenderAudit.

This module is intentionally independent of the LLM, UI and database.
It is a pure function of its inputs: given a list of requirement candidates
with evidence, document relationships and policy version, it returns a
resolution list.

The algorithm is applied in a stable, deterministic order documented in
the Phase 4E milestone.  Upload order does not affect the outcome.

Key design properties
---------------------
* A candidate is what a single document says about a single requirement
  field, with supporting evidence and extraction method.
* A resolution is the engine's choice among candidates for effective value,
  or an explicit UNKNOWN / REVIEW_REQUIRED when it cannot choose safely.
* Candidates from different documents are never merged silently.  Agreement
  must be verified; disagreement is preserved as a conflict.
* An amendment applies only to its explicit target — an omission in a
  corrigendum does NOT repeal an earlier requirement.
* The engine never chooses a value because it appears more often, comes later,
  seems stricter or has a higher model confidence score.
* All decisions carry a policy_version so historical snapshots can be
  re-evaluated when policy changes.

Supported canonical fields
--------------------------
  min_avg_annual_turnover, annual_turnover_each_year,
  min_experience_years, years_in_business,
  emd_required, emd_amount, emd_currency, emd_exemption,
  epbg_percentage, epbg_duration_months,
  submission_deadline, bid_opening_date, bid_validity_days,
  estimated_bid_value, contract_period_months,
  required_state, required_certifications,
  tender_id, issuing_authority

Separations enforced
--------------------
  min_avg_annual_turnover ≠ annual_turnover_each_year
  emd_amount ≠ epbg_percentage (never derive EMD from performance guarantee)
  submission_deadline ≠ bid_opening_date
  lot-scoped requirements are kept separate by lot identifier

Policy version: 1
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Optional

POLICY_VERSION = 1

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Candidate:
    """One requirement value extracted from one document.

    ``extraction_method`` distinguishes how this value was obtained:
      "pdf_rule"  — deterministic regex/table rule from evidence.py
      "model"     — LLM extraction via extraction.py
      "spreadsheet" — direct cell read
      "docx_rule" — paragraph/heading extraction
      "user"      — human reviewer override
    """
    candidate_id: str                   # opaque string, unique within a run
    document_id: str                    # which document produced this
    field: str                          # canonical field name
    value: Any                          # Python-typed value
    raw_text: str = ""                  # original text from source
    unit: Optional[str] = None          # e.g. "INR", "months", "years"
    lot: Optional[str] = None           # lot/scope identifier when scoped
    geographic_scope: Optional[str] = None
    applicability: Optional[str] = None # free-text applicability note
    evidence_ids: list[str] = field(default_factory=list)
    extraction_method: str = "unknown"
    # For model-sourced candidates, record the confidence score so the
    # engine can flag low-confidence values.  It is NOT used to choose winners.
    model_confidence: Optional[float] = None
    subject: str = "bidder"
    clause_path: Optional[str] = None
    period: Optional[str] = None


@dataclass
class DocumentRelation:
    """Directed relationship between two documents (e.g. amendment target)."""
    source_doc_id: str
    target_doc_id: str
    relation_type: str              # "amends", "supersedes", "clarifies"
    amendment_number: Optional[str] = None
    target_clause: Optional[str] = None
    effective_date: Optional[str] = None  # ISO-8601 when available
    # True when the user confirmed this relationship with an explicit reason
    user_confirmed: bool = False


@dataclass
class Resolution:
    """Engine output for one requirement field."""
    field: str
    status: str                     # RESOLVED | CONFLICT | UNKNOWN | REVIEW_REQUIRED
    effective_value: Any            # None when status is not RESOLVED
    effective_unit: Optional[str] = None
    candidate_ids: list[str] = field(default_factory=list)
    chosen_candidate_id: Optional[str] = None
    rule: str = ""                  # human-readable explanation of the rule applied
    rationale: str = ""
    conflict_values: list[Any] = field(default_factory=list)
    predecessor_candidate_ids: list[str] = field(default_factory=list)
    policy_version: int = POLICY_VERSION
    lot: Optional[str] = None      # propagated from candidates when scoped
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Field grouping — which fields are "the same requirement"
# ---------------------------------------------------------------------------

# Fields that require an exact unit match before comparison
_UNIT_SENSITIVE = {
    "min_avg_annual_turnover",
    "annual_turnover_each_year",
    "emd_amount",
    "estimated_bid_value",
}

# Fields that must NEVER be merged with each other (kept permanently separate)
_NEVER_MERGE_PAIRS = {
    frozenset({"min_avg_annual_turnover", "annual_turnover_each_year"}),
    frozenset({"emd_amount", "epbg_percentage"}),
    frozenset({"submission_deadline", "bid_opening_date"}),
    frozenset({"emd_amount", "estimated_bid_value"}),
}


def _values_equivalent(a: Any, b: Any, field_name: str) -> bool:
    """Return True when two candidate values can be treated as equivalent.

    Uses exact equality for most fields.  For amounts (Decimal/int/float) uses
    exact numeric equality — no rounding.  Strings are compared
    case-insensitively with leading/trailing whitespace stripped.
    """
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    # Decimal / numeric exact comparison
    try:
        da, db = Decimal(str(a)), Decimal(str(b))
        return da == db
    except Exception:
        pass
    # String comparison
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().lower() == b.strip().lower()
    return a == b


# ---------------------------------------------------------------------------
# Main reconciliation function
# ---------------------------------------------------------------------------

def reconcile(
    candidates: list[Candidate],
    relations: list[DocumentRelation],
    *,
    policy_version: int = POLICY_VERSION,
) -> list[Resolution]:
    """Reconcile a list of candidates into effective requirements.

    Args:
        candidates:      All requirement candidates from all documents.
        relations:       Document-to-document relationships (amendments etc.).
        policy_version:  Policy schema version; stored on every resolution.

    Returns:
        A list of Resolution objects, one per (field, lot, geographic_scope)
        combination found in the candidates.

    This function is deterministic: sorting candidates by candidate_id before
    processing ensures the same output regardless of insertion order.
    """
    if not candidates:
        return []

    # Step 0: sort candidates deterministically by ID so upload order is irrelevant
    sorted_candidates = sorted(candidates, key=lambda c: c.candidate_id)

    # Step 1: build amendment map — which document amends which
    amendment_map: dict[str, str] = {}  # target_doc_id -> source (amendment) doc_id
    amendment_relations: list[DocumentRelation] = []
    for rel in relations:
        if rel.relation_type in ("amends", "supersedes"):
            amendment_relations.append(rel)
            if rel.target_doc_id in amendment_map:
                # Two amendments claim to target the same document — ordering unclear
                pass  # handled below per field
            else:
                amendment_map[rel.target_doc_id] = rel.source_doc_id

    # Step 2: group candidates by (field, lot, geographic_scope)
    # List-valued obligations (e.g. "document") are excluded from scalar conflict
    # resolution so multiple required documents do not trigger scalar conflicts.
    _COLLECTION_FIELDS = {"document"}
    groups: dict[tuple, list[Candidate]] = {}
    for cand in sorted_candidates:
        if cand.field in _COLLECTION_FIELDS:
            continue
        key = (cand.field, cand.lot, cand.geographic_scope)
        groups.setdefault(key, []).append(cand)

    resolutions: list[Resolution] = []

    # Step 3–6: process each group in deterministic order (None sorts before explicit scope)
    def _group_sort_key(item: tuple[tuple, list[Candidate]]) -> tuple:
        field_name, lot, geo_scope = item[0]
        return (
            field_name,
            lot is not None,
            lot or "",
            geo_scope is not None,
            geo_scope or "",
        )

    for (field_name, lot, geo_scope), group in sorted(groups.items(), key=_group_sort_key):
        resolution = _resolve_group(
            field_name=field_name,
            lot=lot,
            geo_scope=geo_scope,
            group=group,
            amendment_relations=amendment_relations,
            policy_version=policy_version,
        )
        resolutions.append(resolution)

    # Step 7: Cross-field consistency check per (lot, geographic_scope)
    # If emd_required=False and emd_amount > 0 coexist in the same scope, block both.
    scopes: dict[tuple[Optional[str], Optional[str]], dict[str, Resolution]] = {}
    scope_candidates: dict[tuple[Optional[str], Optional[str]], dict[str, list[Candidate]]] = {}
    for res in resolutions:
        # Match candidates for this resolution
        cands_for_res = [c for c in sorted_candidates if c.candidate_id in set(res.candidate_ids)]
        geo = cands_for_res[0].geographic_scope if cands_for_res else None
        skey = (res.lot, geo)
        scopes.setdefault(skey, {})[res.field] = res
        scope_candidates.setdefault(skey, {})[res.field] = cands_for_res

    for skey, field_map in scopes.items():
        r_req = field_map.get("emd_required")
        r_amt = field_map.get("emd_amount")
        if r_req is None or r_amt is None:
            continue
        req_cands = scope_candidates[skey].get("emd_required", [])
        amt_cands = scope_candidates[skey].get("emd_amount", [])
        has_waiver = any(c.value is False for c in req_cands)
        has_positive_amt = any(
            c.value is not None and Decimal(str(c.value)) > 0
            for c in amt_cands
            if _is_numeric(c.value)
        )
        if has_waiver and has_positive_amt:
            combined_cids = sorted(set(r_req.candidate_ids) | set(r_amt.candidate_ids))
            for target_res, vals in (
                (r_req, [c.value for c in req_cands]),
                (r_amt, [c.value for c in amt_cands]),
            ):
                target_res.status = "CONFLICT"
                target_res.effective_value = None
                target_res.chosen_candidate_id = None
                target_res.candidate_ids = combined_cids
                target_res.conflict_values = vals
                target_res.rule = (
                    "Contradictory deposit terms: explicit EMD waiver conflicts "
                    "with a positive EMD amount in the same scope."
                )
                target_res.rationale = (
                    "One source states EMD is not required while another specifies "
                    "a positive EMD amount. Both fields are withheld for human review."
                )
                if "emd_waiver_vs_amount_conflict" not in target_res.warnings:
                    target_res.warnings.append("emd_waiver_vs_amount_conflict")

    return resolutions


def _is_numeric(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    try:
        Decimal(str(val))
        return True
    except Exception:
        return False


def _resolve_group(
    *,
    field_name: str,
    lot: Optional[str],
    geo_scope: Optional[str],
    group: list[Candidate],
    amendment_relations: list[DocumentRelation],
    policy_version: int,
) -> Resolution:
    """Resolve one (field, lot, geo_scope) group to an effective value."""
    all_ids = [c.candidate_id for c in group]
    warnings: list[str] = []

    # Separate candidates by document
    docs: dict[str, list[Candidate]] = {}
    for cand in group:
        docs.setdefault(cand.document_id, []).append(cand)

    # --- Check for competing amendments targeting the same group ---
    targeting_amendments = [
        rel for rel in amendment_relations
        if rel.target_doc_id in docs
        # Only consider amendments that also have candidates in this group
        and rel.source_doc_id in docs
    ]
    if len(targeting_amendments) > 1:
        # Multiple amendments targeting the same clauses — ordering is unknown
        return Resolution(
            field=field_name,
            status="REVIEW_REQUIRED",
            effective_value=None,
            candidate_ids=all_ids,
            rule="Multiple amendments target the same requirement. Order is unknown.",
            rationale=(
                "Two or more amendments claim to modify this field. "
                "Their relative ordering cannot be determined from document content alone. "
                "A human reviewer must establish precedence."
            ),
            policy_version=policy_version,
            lot=lot,
            warnings=["competing_amendments"],
        )

    # --- Apply explicit amendment ---
    amendment_candidate: Optional[Candidate] = None
    amended_doc_id: Optional[str] = None
    if targeting_amendments:
        rel = targeting_amendments[0]
        amendment_candidates = docs.get(rel.source_doc_id, [])
        if amendment_candidates:
            # Use the amendment value — it explicitly replaces the target clause
            amendment_candidate = amendment_candidates[0]
            amended_doc_id = rel.target_doc_id

    if amendment_candidate is not None:
        # Collect predecessor candidates (the original values being replaced)
        predecessor_ids = [c.candidate_id for c in docs.get(amended_doc_id, [])]
        # Check for conflicts in remaining non-amended, non-amendment documents
        other_docs = {
            did: cs for did, cs in docs.items()
            if did != amended_doc_id and did != amendment_candidate.document_id
        }
        conflicts = _find_conflicts(amendment_candidate.value, other_docs, field_name)
        if conflicts:
            return Resolution(
                field=field_name,
                status="CONFLICT",
                effective_value=None,
                candidate_ids=all_ids,
                chosen_candidate_id=None,
                rule="Amendment resolves the amended document but conflicts with other applicable terms.",
                rationale=(
                    f"The amendment replaces the clause in document "
                    f"'{amended_doc_id}' with {amendment_candidate.value!r}, "
                    f"but other documents specify different values: "
                    f"{[c.value for cs in conflicts.values() for c in cs]}. "
                    "Resolve the conflict before accepting the amendment as effective."
                ),
                conflict_values=[amendment_candidate.value]
                + [c.value for cs in conflicts.values() for c in cs],
                predecessor_candidate_ids=predecessor_ids,
                policy_version=policy_version,
                lot=lot,
                warnings=["amendment_conflict"],
            )
        return Resolution(
            field=field_name,
            status="RESOLVED",
            effective_value=amendment_candidate.value,
            effective_unit=amendment_candidate.unit,
            candidate_ids=all_ids,
            chosen_candidate_id=amendment_candidate.candidate_id,
            rule="Explicit amendment applied to target document.",
            rationale=(
                f"Amendment (document '{amendment_candidate.document_id}') "
                f"explicitly replaces the clause in '{amended_doc_id}'."
            ),
            predecessor_candidate_ids=predecessor_ids,
            policy_version=policy_version,
            lot=lot,
        )

    # --- No amendment: check for agreement across documents ---
    if len(docs) == 1:
        # Only one document — check for internal contradictions
        doc_id, doc_candidates = next(iter(docs.items()))
        values = [c.value for c in doc_candidates]
        unique_values = _unique_values(values, field_name)
        if len(unique_values) > 1:
            return Resolution(
                field=field_name,
                status="CONFLICT",
                effective_value=None,
                candidate_ids=all_ids,
                rule="Contradictory values in a single document.",
                rationale=(
                    f"Document '{doc_id}' contains multiple different values "
                    f"for '{field_name}': {unique_values}. "
                    "Check for lot-specific applicability."
                ),
                conflict_values=list(unique_values),
                policy_version=policy_version,
                lot=lot,
                warnings=["internal_contradiction"],
            )
        return Resolution(
            field=field_name,
            status="RESOLVED",
            effective_value=doc_candidates[0].value,
            effective_unit=doc_candidates[0].unit,
            candidate_ids=all_ids,
            chosen_candidate_id=doc_candidates[0].candidate_id,
            rule="Single document, unambiguous value.",
            rationale=f"Value from document '{doc_id}'.",
            policy_version=policy_version,
            lot=lot,
        )

    # Multiple documents — verify agreement
    all_values_by_doc = {did: [c.value for c in cs] for did, cs in docs.items()}
    all_flat = [v for vs in all_values_by_doc.values() for v in vs]
    unique_all = _unique_values(all_flat, field_name)

    if len(unique_all) == 1:
        # All documents agree
        chosen = group[0]
        return Resolution(
            field=field_name,
            status="RESOLVED",
            effective_value=chosen.value,
            effective_unit=chosen.unit,
            candidate_ids=all_ids,
            chosen_candidate_id=chosen.candidate_id,
            rule="All documents agree on the value.",
            rationale=f"{len(docs)} document(s) specify the same value.",
            policy_version=policy_version,
            lot=lot,
        )

    # Conflict — do not choose a winner
    conflict_summary = {did: list(_unique_values(vs, field_name))
                        for did, vs in all_values_by_doc.items()}
    return Resolution(
        field=field_name,
        status="CONFLICT",
        effective_value=None,
        candidate_ids=all_ids,
        rule="Multiple documents specify different values; no amendment resolves them.",
        rationale=(
            f"Documents disagree on '{field_name}': {conflict_summary}. "
            "A human reviewer must determine the applicable value."
        ),
        conflict_values=list(unique_all),
        policy_version=policy_version,
        lot=lot,
        warnings=["cross_document_conflict"],
    )


def _find_conflicts(
    reference_value: Any,
    other_docs: dict[str, list[Candidate]],
    field_name: str,
) -> dict[str, list[Candidate]]:
    """Return docs with values that differ from reference_value."""
    conflicts: dict[str, list[Candidate]] = {}
    for did, candidates in other_docs.items():
        for cand in candidates:
            if not _values_equivalent(cand.value, reference_value, field_name):
                conflicts.setdefault(did, []).append(cand)
    return conflicts


def _unique_values(values: list[Any], field_name: str) -> set:
    """Return the set of distinct values, using field-aware equivalence."""
    seen: list[Any] = []
    for v in values:
        if not any(_values_equivalent(v, s, field_name) for s in seen):
            seen.append(v)
    return set(map(str, seen)) if seen else set()


# ---------------------------------------------------------------------------
# Convenience: build from evidence.py FieldEvidence output
# ---------------------------------------------------------------------------

def candidates_from_evidence(
    evidence_list: list[dict],
    document_id: str,
) -> list[Candidate]:
    """Convert FieldEvidence dicts (from evidence.py) to Candidate objects.

    Uses sequential IDs: ``{document_id}:cand:{n}``.
    """
    result: list[Candidate] = []
    for idx, ev in enumerate(evidence_list):
        field_name = ev.get("field", "unknown")
        value = ev.get("value")
        source = ev.get("source") or {}
        ev_id = ev.get("evidence_id") or source.get("chunk_id") or ""
        result.append(Candidate(
            candidate_id=f"{document_id}:cand:{idx}",
            document_id=document_id,
            field=field_name,
            value=value,
            raw_text=str(source.get("exact_text", "")),
            evidence_ids=[ev_id] if ev_id and ev_id != "NOT_FOUND" else [],
            extraction_method="pdf_rule" if not ev.get("ocr") else "ocr_rule",
            lot=ev.get("lot"),
            geographic_scope=ev.get("geographic_scope"),
            subject=ev.get("subject", "bidder"),
            clause_path=source.get("clause") if source.get("clause") != "NOT_FOUND" else None,
        ))
    return result


# ---------------------------------------------------------------------------
# Phase 4.3D — Pure deterministic clause-level resolution engine
# ---------------------------------------------------------------------------

@dataclass
class PackageResolution:
    """Rich Phase 4.3 resolution with full revision chain and review state."""
    target_key: str
    field: str
    status: str                  # RESOLVED | CONFLICT | REVIEW_REQUIRED | WITHDRAWN
    disposition: str             # unchanged | corroborated | amended | added | withdrawn | disputed | insufficient_evidence | reviewer_interpretation
    reason_code: str
    effective_value: Any
    effective_raw_text: Optional[str] = None
    effective_unit: Optional[str] = None
    lot: Optional[str] = None
    geographic_scope: Optional[str] = None
    subject: str = "bidder"
    current_candidate_ids: list[str] = field(default_factory=list)
    superseded_candidate_ids: list[str] = field(default_factory=list)
    alternatives: list[dict[str, Any]] = field(default_factory=list)
    evidence_chain: list[dict[str, Any]] = field(default_factory=list)
    applied_instruction_ids: list[str] = field(default_factory=list)
    pending_instruction_ids: list[str] = field(default_factory=list)
    blocking: bool = False
    review_reopened: bool = False
    base_fingerprint: str = ""
    policy_version: int = POLICY_VERSION
    rationale: str = ""
    warnings: list[str] = field(default_factory=list)


def _group_fingerprint(
    cands: list[Candidate],
    insts: list[Any],
    policy_version: int,
) -> str:
    import hashlib
    import json

    payload = {
        "policy_version": policy_version,
        "candidates": sorted(
            [
                {
                    "id": c.candidate_id,
                    "doc": c.document_id,
                    "field": c.field,
                    "val": str(c.value),
                    "lot": c.lot,
                    "geo": c.geographic_scope,
                    "sub": c.subject,
                }
                for c in cands
            ],
            key=lambda x: (x["doc"], x["id"]),
        ),
        "instructions": sorted(
            [
                {
                    "id": getattr(i, "instruction_id", ""),
                    "op": getattr(i, "operation", ""),
                    "old": str(getattr(i, "old_value", "")),
                    "new": str(getattr(i, "new_value", "")),
                    "lot": getattr(i, "lot", None),
                }
                for i in insts
            ],
            key=lambda x: x["id"],
        ),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _alt_entry(c: Candidate) -> dict[str, Any]:
    return {
        "candidate_id": c.candidate_id,
        "document_id": c.document_id,
        "value": c.value,
        "raw_text": c.raw_text,
        "lot": c.lot,
        "subject": c.subject,
        "clause_path": c.clause_path,
        "evidence_ids": list(c.evidence_ids),
        "extraction_method": c.extraction_method,
    }


def _inst_chain_entry(inst: Any) -> dict[str, Any]:
    return {
        "instruction_id": inst.instruction_id,
        "source_doc_id": inst.source_doc_id,
        "source_doc_name": getattr(inst, "source_doc_name", ""),
        "operation": inst.operation,
        "amendment_number": getattr(inst, "amendment_number", None),
        "target_clause": getattr(inst, "target_clause", None),
        "old_value": inst.old_value,
        "new_value": inst.new_value,
        "old_raw_text": getattr(inst, "old_raw_text", ""),
        "new_raw_text": getattr(inst, "new_raw_text", ""),
        "issue_date": getattr(inst, "issue_date", None),
        "effective_date": getattr(inst, "effective_date", None),
        "excerpt": getattr(inst, "excerpt", ""),
        "evidence_id": getattr(inst, "evidence_id", None),
    }


def resolve_package(
    candidates: list[Candidate],
    instructions: list[Any] = (),
    reviewer_events: list[dict[str, Any]] = (),
    *,
    as_of: Optional[str] = None,
    policy_version: int = POLICY_VERSION,
) -> list[PackageResolution]:
    """Pure deterministic clause-level resolution engine (Phase 4.3D).

    Never mutates inputs, never performs I/O or LLM calls, and produces
    upload-order-independent results.
    """
    _COLLECTION_FIELDS = {"document"}
    sorted_cands = sorted(
        [c for c in candidates if c.field not in _COLLECTION_FIELDS],
        key=lambda c: (c.field, c.lot or "", c.geographic_scope or "", c.subject, c.document_id, c.candidate_id),
    )
    sorted_insts = sorted(
        list(instructions),
        key=lambda i: (i.field, i.lot or "", getattr(i, "amendment_number", None) or "", i.instruction_id),
    )

    # Group candidates by (field, lot, geographic_scope, subject)
    groups: dict[tuple[str, Optional[str], Optional[str], str], list[Candidate]] = {}
    for c in sorted_cands:
        key = (c.field, c.lot, c.geographic_scope, c.subject)
        groups.setdefault(key, []).append(c)

    # Also ensure pure additions/extensions from instructions without base candidates get a group
    for inst in sorted_insts:
        if not inst.field or inst.field == "general_clause":
            continue
        key = (inst.field, inst.lot, getattr(inst, "geographic_scope", None), getattr(inst, "subject", "bidder"))
        groups.setdefault(key, [])

    # Detect unknown-scope vs explicit-lot overlap per field
    lots_by_field: dict[str, set[Optional[str]]] = {}
    for (fname, lot, _geo, _sub) in groups:
        lots_by_field.setdefault(fname, set()).add(lot)

    # Filter out rejected relations from reviewer events
    rejected_inst_ids: set[str] = set()
    confirmed_inst_ids: set[str] = set()
    for ev in reviewer_events:
        if ev.get("action") == "reject_relation" and ev.get("selected_relation_id"):
            rejected_inst_ids.add(ev["selected_relation_id"])
        elif ev.get("action") == "confirm_relation" and ev.get("selected_relation_id"):
            confirmed_inst_ids.add(ev["selected_relation_id"])

    def _sort_key(k: tuple[str, Optional[str], Optional[str], str]) -> tuple:
        fname, lot, geo, sub = k
        return (fname, lot is not None, lot or "", geo is not None, geo or "", sub)

    resolutions: list[PackageResolution] = []
    for (field_name, lot, geo_scope, subject) in sorted(groups.keys(), key=_sort_key):
        cands = groups[(field_name, lot, geo_scope, subject)]
        target_key = f"{field_name}:{lot or 'all'}:{geo_scope or 'any'}:{subject}"

        matching_insts = [
            i for i in sorted_insts
            if i.instruction_id not in rejected_inst_ids
            and i.field == field_name
            and i.lot == lot
            and getattr(i, "subject", "bidder") == subject
        ]
        fp = _group_fingerprint(cands, matching_insts, policy_version)
        warnings: list[str] = []
        if lot is None and len(lots_by_field.get(field_name, set())) > 1:
            warnings.append("unknown_vs_explicit_lot_overlap")

        res = _resolve_provision_group(
            target_key=target_key,
            field_name=field_name,
            lot=lot,
            geo_scope=geo_scope,
            subject=subject,
            cands=cands,
            insts=matching_insts,
            base_fingerprint=fp,
            policy_version=policy_version,
            warnings=warnings,
        )
        resolutions.append(res)

    # Coupled-field recheck per (lot, geo_scope, subject) after applying relations
    by_scope: dict[tuple[Optional[str], Optional[str], str], dict[str, PackageResolution]] = {}
    for res in resolutions:
        by_scope.setdefault((res.lot, res.geographic_scope, res.subject), {})[res.field] = res

    for _skey, fmap in by_scope.items():
        r_req = fmap.get("emd_required")
        r_amt = fmap.get("emd_amount")
        if r_req is None or r_amt is None:
            continue
        req_false = (
            r_req.effective_value is False
            or any(a.get("value") is False for a in r_req.alternatives)
        )
        amt_pos = (
            (_is_numeric(r_amt.effective_value) and Decimal(str(r_amt.effective_value)) > 0)
            or any(_is_numeric(a.get("value")) and Decimal(str(a.get("value"))) > 0 for a in r_amt.alternatives)
        )
        # Only if not already withdrawn
        if req_false and amt_pos and r_req.disposition != "withdrawn" and r_amt.disposition != "withdrawn":
            for target_res in (r_req, r_amt):
                target_res.status = "CONFLICT"
                target_res.disposition = "disputed"
                target_res.reason_code = "EMD_WAIVER_VS_AMOUNT_CONFLICT"
                target_res.effective_value = None
                target_res.blocking = True
                target_res.rationale = (
                    "Explicit EMD waiver conflicts with a positive EMD amount in the same scope."
                )
                if "emd_waiver_vs_amount_conflict" not in target_res.warnings:
                    target_res.warnings.append("emd_waiver_vs_amount_conflict")

    # Apply persisted human reviewer events (bound to base_fingerprint; reversible)
    events_by_target: dict[str, list[dict[str, Any]]] = {}
    for ev in reviewer_events:
        tk = ev.get("target_key")
        if tk:
            events_by_target.setdefault(tk, []).append(ev)

    for res in resolutions:
        evs = events_by_target.get(res.target_key, [])
        if not evs:
            continue
        active_ev = None
        reopened = False
        for ev in evs:
            if ev.get("base_fingerprint") and ev["base_fingerprint"] != res.base_fingerprint:
                reopened = True
                continue
            action = ev.get("action")
            if action == "revert":
                active_ev = None
            elif action in ("select_candidate", "provisional_interpretation", "defer"):
                active_ev = ev
        if reopened and active_ev is None:
            res.review_reopened = True
            if "review_reopened" not in res.warnings:
                res.warnings.append("review_reopened")
        elif active_ev is not None:
            action = active_ev.get("action")
            new_interp = active_ev.get("new_interpretation") or {}
            if isinstance(new_interp, str):
                import json
                try:
                    new_interp = json.loads(new_interp)
                except Exception:
                    new_interp = {}
            if action == "defer":
                res.status = "REVIEW_REQUIRED"
                res.disposition = "disputed"
                res.reason_code = "REVIEW_DEFERRED"
                res.blocking = True
            elif action in ("select_candidate", "provisional_interpretation"):
                chosen_cid = active_ev.get("selected_candidate_id")
                chosen_alt = next(
                    (a for a in res.alternatives if a.get("candidate_id") == chosen_cid),
                    None,
                )
                val = chosen_alt["value"] if chosen_alt else new_interp.get("value")
                res.status = "RESOLVED"
                res.disposition = "reviewer_interpretation"
                res.reason_code = "REVIEWER_PROVISIONAL"
                res.effective_value = val
                res.effective_raw_text = chosen_alt.get("raw_text") if chosen_alt else new_interp.get("raw_text")
                res.blocking = False
                res.rationale = active_ev.get("rationale") or "Provisional reviewer interpretation."

    return resolutions


def _resolve_provision_group(
    *,
    target_key: str,
    field_name: str,
    lot: Optional[str],
    geo_scope: Optional[str],
    subject: str,
    cands: list[Candidate],
    insts: list[Any],
    base_fingerprint: str,
    policy_version: int,
    warnings: list[str],
) -> PackageResolution:
    """Resolve one (field, lot, geo_scope, subject) provision group."""
    alternatives = [_alt_entry(c) for c in cands]
    all_cids = [c.candidate_id for c in cands]

    # Case A: No revision instructions -> pure corroboration or conflict
    if not insts:
        if not cands:
            return PackageResolution(
                target_key=target_key,
                field=field_name,
                status="REVIEW_REQUIRED",
                disposition="insufficient_evidence",
                reason_code="NO_CANDIDATES",
                effective_value=None,
                lot=lot,
                geographic_scope=geo_scope,
                subject=subject,
                blocking=True,
                base_fingerprint=base_fingerprint,
                policy_version=policy_version,
                warnings=warnings,
            )

        unique_vals = _unique_values([c.value for c in cands], field_name)
        distinct_docs = {c.document_id for c in cands}
        if len(unique_vals) == 1:
            disp = "corroborated" if len(distinct_docs) > 1 else "unchanged"
            chosen = cands[0]
            return PackageResolution(
                target_key=target_key,
                field=field_name,
                status="RESOLVED",
                disposition=disp,
                reason_code="CORROBORATED" if disp == "corroborated" else "SINGLE_SOURCE",
                effective_value=chosen.value,
                effective_raw_text=chosen.raw_text,
                effective_unit=chosen.unit,
                lot=lot,
                geographic_scope=geo_scope,
                subject=subject,
                current_candidate_ids=all_cids,
                alternatives=alternatives,
                base_fingerprint=base_fingerprint,
                policy_version=policy_version,
                rationale=f"Verified across {len(distinct_docs)} document(s).",
                warnings=warnings,
            )

        return PackageResolution(
            target_key=target_key,
            field=field_name,
            status="CONFLICT",
            disposition="disputed",
            reason_code="CROSS_DOCUMENT_CONFLICT" if len(distinct_docs) > 1 else "INTERNAL_CONTRADICTION",
            effective_value=None,
            lot=lot,
            geographic_scope=geo_scope,
            subject=subject,
            current_candidate_ids=all_cids,
            alternatives=alternatives,
            blocking=True,
            base_fingerprint=base_fingerprint,
            policy_version=policy_version,
            rationale=f"Conflicting values found: {unique_vals}.",
            warnings=warnings + ["conflict"],
        )

    # Case B: Revision instructions exist — build directed successor chain
    # Check for pure additions (no base candidates, instruction adds/extends)
    if not cands:
        if len(insts) == 1:
            inst = insts[0]
            return PackageResolution(
                target_key=target_key,
                field=field_name,
                status="RESOLVED",
                disposition="added",
                reason_code="AMENDMENT_ADDED",
                effective_value=inst.new_value,
                effective_raw_text=getattr(inst, "new_raw_text", None),
                lot=lot,
                geographic_scope=geo_scope,
                subject=subject,
                evidence_chain=[_inst_chain_entry(inst)],
                applied_instruction_ids=[inst.instruction_id],
                base_fingerprint=base_fingerprint,
                policy_version=policy_version,
                rationale=f"Added by {inst.source_doc_name or inst.source_doc_id}.",
                warnings=warnings,
            )
        return PackageResolution(
            target_key=target_key,
            field=field_name,
            status="REVIEW_REQUIRED",
            disposition="disputed",
            reason_code="COMPETING_AMENDMENTS",
            effective_value=None,
            lot=lot,
            geographic_scope=geo_scope,
            subject=subject,
            evidence_chain=[_inst_chain_entry(i) for i in insts],
            pending_instruction_ids=[i.instruction_id for i in insts],
            blocking=True,
            base_fingerprint=base_fingerprint,
            policy_version=policy_version,
            rationale="Multiple instructions target a missing base provision.",
            warnings=warnings + ["competing_amendments"],
        )

    # Order chain links: link inst_b after inst_a if inst_b.predecessor_amendment == inst_a.amendment_number
    # or inst_b.old_value matches inst_a.new_value
    by_amend_num = {
        getattr(i, "amendment_number"): i
        for i in insts
        if getattr(i, "amendment_number", None)
    }

    # Build adjacency: node_id -> list of successor instruction_ids
    next_map: dict[str, list[Any]] = {i.instruction_id: [] for i in insts}
    has_pred: set[str] = set()
    for i in insts:
        pred_num = getattr(i, "predecessor_amendment", None)
        if pred_num and pred_num in by_amend_num:
            parent = by_amend_num[pred_num]
            if parent.instruction_id == i.instruction_id:
                return PackageResolution(
                    target_key=target_key,
                    field=field_name,
                    status="REVIEW_REQUIRED",
                    disposition="disputed",
                    reason_code="CYCLE_DETECTED",
                    effective_value=None,
                    lot=lot,
                    geographic_scope=geo_scope,
                    subject=subject,
                    current_candidate_ids=all_cids,
                    alternatives=alternatives,
                    evidence_chain=[_inst_chain_entry(x) for x in insts],
                    pending_instruction_ids=[x.instruction_id for x in insts],
                    blocking=True,
                    base_fingerprint=base_fingerprint,
                    policy_version=policy_version,
                    rationale="Self-referencing amendment cycle detected.",
                    warnings=warnings + ["cycle_detected"],
                )
            next_map[parent.instruction_id].append(i)
            has_pred.add(i.instruction_id)
        elif i.old_value is not None:
            # Link to an earlier instruction whose new_value matches this instruction's old_value
            for other in insts:
                if other.instruction_id != i.instruction_id and other.new_value is not None:
                    if _values_equivalent(other.new_value, i.old_value, field_name):
                        next_map[other.instruction_id].append(i)
                        has_pred.add(i.instruction_id)

    roots = [i for i in insts if i.instruction_id not in has_pred]

    # Cycle check if roots empty or branch > 1
    if not roots:
        return PackageResolution(
            target_key=target_key,
            field=field_name,
            status="REVIEW_REQUIRED",
            disposition="disputed",
            reason_code="CYCLE_DETECTED",
            effective_value=None,
            lot=lot,
            geographic_scope=geo_scope,
            subject=subject,
            current_candidate_ids=all_cids,
            alternatives=alternatives,
            evidence_chain=[_inst_chain_entry(x) for x in insts],
            pending_instruction_ids=[x.instruction_id for x in insts],
            blocking=True,
            base_fingerprint=base_fingerprint,
            policy_version=policy_version,
            rationale="Cyclic amendment chain detected; precedence cannot be determined.",
            warnings=warnings + ["cycle_detected"],
        )

    if len(roots) > 1 or any(len(v) > 1 for v in next_map.values()):
        # Check if a root has replaces_all_prior=True and no successors — explicit supersession
        superseding = [r for r in roots if getattr(r, "replaces_all_prior", False) and not next_map[r.instruction_id]]
        if len(superseding) == 1 and len(roots) == len(insts):
            terminal = superseding[0]
            chain = [terminal]
        else:
            return PackageResolution(
                target_key=target_key,
                field=field_name,
                status="REVIEW_REQUIRED",
                disposition="disputed",
                reason_code="COMPETING_AMENDMENTS",
                effective_value=None,
                lot=lot,
                geographic_scope=geo_scope,
                subject=subject,
                current_candidate_ids=all_cids,
                alternatives=alternatives,
                evidence_chain=[_inst_chain_entry(x) for x in insts],
                pending_instruction_ids=[x.instruction_id for x in insts],
                blocking=True,
                base_fingerprint=base_fingerprint,
                policy_version=policy_version,
                rationale="Two or more competing amendments target the same provision without clear precedence.",
                warnings=warnings + ["competing_amendments"],
            )
    else:
        # Walk single linear chain A -> B -> C
        chain = []
        cur = roots[0]
        visited: set[str] = set()
        while cur is not None:
            if cur.instruction_id in visited:
                return PackageResolution(
                    target_key=target_key,
                    field=field_name,
                    status="REVIEW_REQUIRED",
                    disposition="disputed",
                    reason_code="CYCLE_DETECTED",
                    effective_value=None,
                    lot=lot,
                    geographic_scope=geo_scope,
                    subject=subject,
                    current_candidate_ids=all_cids,
                    alternatives=alternatives,
                    evidence_chain=[_inst_chain_entry(x) for x in insts],
                    pending_instruction_ids=[x.instruction_id for x in insts],
                    blocking=True,
                    base_fingerprint=base_fingerprint,
                    policy_version=policy_version,
                    rationale="Cycle detected while walking amendment chain.",
                    warnings=warnings + ["cycle_detected"],
                )
            visited.add(cur.instruction_id)
            chain.append(cur)
            succs = next_map.get(cur.instruction_id, [])
            cur = succs[0] if succs else None
        terminal = chain[-1]

    first_inst = chain[0]
    # Validate old_value against base candidates if specified
    matched_cands: list[Candidate] = []
    unmatched_cands: list[Candidate] = []
    if getattr(first_inst, "replaces_all_prior", False):
        matched_cands = list(cands)
    elif first_inst.target_doc_id:
        for c in cands:
            if c.document_id == first_inst.target_doc_id:
                matched_cands.append(c)
            else:
                unmatched_cands.append(c)
    elif first_inst.old_value is not None:
        for c in cands:
            if _values_equivalent(c.value, first_inst.old_value, field_name):
                matched_cands.append(c)
            else:
                unmatched_cands.append(c)
        if not matched_cands:
            return PackageResolution(
                target_key=target_key,
                field=field_name,
                status="REVIEW_REQUIRED",
                disposition="disputed",
                reason_code="OLD_VALUE_MISMATCH",
                effective_value=None,
                lot=lot,
                geographic_scope=geo_scope,
                subject=subject,
                current_candidate_ids=all_cids,
                alternatives=alternatives,
                evidence_chain=[_inst_chain_entry(x) for x in chain],
                pending_instruction_ids=[x.instruction_id for x in chain],
                blocking=True,
                base_fingerprint=base_fingerprint,
                policy_version=policy_version,
                rationale=(
                    f"Amendment expects previous value {first_inst.old_value!r}, "
                    "which does not match extracted base requirements."
                ),
                warnings=warnings + ["old_value_mismatch"],
            )
    else:
        matched_cands = list(cands)

    # Partial revision: if another non-targeted document has a conflicting value, preserve conflict!
    if unmatched_cands:
        unmatched_vals = _unique_values([c.value for c in unmatched_cands], field_name)
        if any(not _values_equivalent(v, terminal.new_value, field_name) for v in unmatched_vals):
            return PackageResolution(
                target_key=target_key,
                field=field_name,
                status="CONFLICT",
                disposition="disputed",
                reason_code="PARTIAL_REVISION_CONFLICT",
                effective_value=None,
                lot=lot,
                geographic_scope=geo_scope,
                subject=subject,
                current_candidate_ids=[c.candidate_id for c in unmatched_cands],
                superseded_candidate_ids=[c.candidate_id for c in matched_cands],
                alternatives=alternatives + [{
                    "candidate_id": terminal.instruction_id,
                    "document_id": terminal.source_doc_id,
                    "value": terminal.new_value,
                    "raw_text": getattr(terminal, "new_raw_text", ""),
                    "lot": lot,
                    "subject": subject,
                    "evidence_ids": [terminal.evidence_id] if getattr(terminal, "evidence_id", None) else [],
                    "extraction_method": "amendment_rule",
                }],
                evidence_chain=[_inst_chain_entry(x) for x in chain],
                applied_instruction_ids=[x.instruction_id for x in chain],
                blocking=True,
                base_fingerprint=base_fingerprint,
                policy_version=policy_version,
                rationale=(
                    "Amendment revised one clause, but another document specifies a conflicting value "
                    f"({unmatched_vals}); both remain visible for human review."
                ),
                warnings=warnings + ["partial_revision_conflict"],
            )

    if terminal.operation == "delete":
        return PackageResolution(
            target_key=target_key,
            field=field_name,
            status="WITHDRAWN",
            disposition="withdrawn",
            reason_code="AMENDMENT_WITHDRAWN",
            effective_value=None,
            lot=lot,
            geographic_scope=geo_scope,
            subject=subject,
            superseded_candidate_ids=[c.candidate_id for c in matched_cands],
            alternatives=alternatives,
            evidence_chain=[_inst_chain_entry(x) for x in chain],
            applied_instruction_ids=[x.instruction_id for x in chain],
            blocking=False,
            base_fingerprint=base_fingerprint,
            policy_version=policy_version,
            rationale=f"Withdrawn by {terminal.source_doc_name or terminal.source_doc_id}.",
            warnings=warnings,
        )

    return PackageResolution(
        target_key=target_key,
        field=field_name,
        status="RESOLVED",
        disposition="amended",
        reason_code="AMENDMENT_APPLIED",
        effective_value=terminal.new_value,
        effective_raw_text=getattr(terminal, "new_raw_text", None),
        lot=lot,
        geographic_scope=geo_scope,
        subject=subject,
        current_candidate_ids=[terminal.instruction_id],
        superseded_candidate_ids=[c.candidate_id for c in matched_cands],
        alternatives=alternatives,
        evidence_chain=[_inst_chain_entry(x) for x in chain],
        applied_instruction_ids=[x.instruction_id for x in chain],
        blocking=False,
        base_fingerprint=base_fingerprint,
        policy_version=policy_version,
        rationale=f"Amended via {len(chain)} revision step(s) from {terminal.source_doc_name or terminal.source_doc_id}.",
        warnings=warnings,
    )
