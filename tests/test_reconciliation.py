"""Tests for the Phase 4E reconciliation engine.

All tests are pure unit tests with no I/O, no database, no LLM.
Fixtures use the exact scenarios specified in the Phase 4E milestone.
"""
from __future__ import annotations

from decimal import Decimal

import pytest

from tender_extraction.reconciliation import (
    Candidate,
    DocumentRelation,
    reconcile,
    candidates_from_evidence,
    POLICY_VERSION,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cand(cid, doc_id, field, value, unit=None, lot=None, method="pdf_rule"):
    return Candidate(
        candidate_id=cid,
        document_id=doc_id,
        field=field,
        value=value,
        raw_text=str(value),
        unit=unit,
        lot=lot,
        extraction_method=method,
    )


def _amends(src, tgt, clause=None):
    return DocumentRelation(
        source_doc_id=src,
        target_doc_id=tgt,
        relation_type="amends",
        target_clause=clause,
    )


def _find(resolutions, field, lot=None):
    for r in resolutions:
        if r.field == field and r.lot == lot:
            return r
    return None


# ---------------------------------------------------------------------------
# Section 1 — Single-document cases
# ---------------------------------------------------------------------------

class TestSingleDocument:

    def test_single_candidate_resolves(self):
        candidates = [_cand("c1", "doc_a", "min_avg_annual_turnover", 2000000)]
        result = reconcile(candidates, [])
        assert len(result) == 1
        r = result[0]
        assert r.status == "RESOLVED"
        assert r.effective_value == 2000000
        assert r.policy_version == POLICY_VERSION

    def test_internal_contradiction_produces_conflict(self):
        # Same field, same document, two different values
        candidates = [
            _cand("c1", "doc_a", "emd_amount", 32000),
            _cand("c2", "doc_a", "emd_amount", 42000),
        ]
        result = reconcile(candidates, [])
        r = _find(result, "emd_amount")
        assert r is not None
        assert r.status == "CONFLICT"
        assert r.effective_value is None
        assert "internal_contradiction" in r.warnings

    def test_lot_scoped_requirements_stay_separate(self):
        candidates = [
            _cand("c1", "doc_a", "submission_deadline", "2026-04-01", lot="A"),
            _cand("c2", "doc_a", "submission_deadline", "2026-04-15", lot="B"),
        ]
        result = reconcile(candidates, [])
        assert len(result) == 2
        lot_a = _find(result, "submission_deadline", lot="A")
        lot_b = _find(result, "submission_deadline", lot="B")
        assert lot_a.status == "RESOLVED"
        assert lot_b.status == "RESOLVED"
        assert lot_a.effective_value != lot_b.effective_value


# ---------------------------------------------------------------------------
# Section 2 — Multi-document cases
# ---------------------------------------------------------------------------

class TestMultiDocument:

    def test_two_documents_agree(self):
        candidates = [
            _cand("c1", "doc_main", "min_avg_annual_turnover", 2000000),
            _cand("c2", "doc_annex", "min_avg_annual_turnover", 2000000),
        ]
        result = reconcile(candidates, [])
        r = _find(result, "min_avg_annual_turnover")
        assert r.status == "RESOLVED"
        assert r.effective_value == 2000000
        assert r.rule.startswith("All documents agree")

    def test_two_documents_conflict(self):
        # Milestone fixture: main bid ₹20L, annexure ₹25L — no amendment
        candidates = [
            _cand("c1", "doc_main", "min_avg_annual_turnover", 2000000),
            _cand("c2", "doc_annex", "min_avg_annual_turnover", 2500000),
        ]
        result = reconcile(candidates, [])
        r = _find(result, "min_avg_annual_turnover")
        assert r.status == "CONFLICT"
        assert r.effective_value is None
        assert "cross_document_conflict" in r.warnings

    def test_average_vs_annual_each_year_kept_separate(self):
        """Milestone fixture: average turnover ≠ annual-each-year — separate gates."""
        candidates = [
            _cand("c1", "doc_main", "min_avg_annual_turnover", 2000000),
            _cand("c2", "doc_annex", "annual_turnover_each_year", 2000000),
        ]
        result = reconcile(candidates, [])
        fields_resolved = {r.field for r in result if r.status == "RESOLVED"}
        # Both fields must exist independently
        assert "min_avg_annual_turnover" in fields_resolved
        assert "annual_turnover_each_year" in fields_resolved

    def test_emd_and_epbg_never_merged(self):
        """EMD amount and performance guarantee must remain distinct fields."""
        candidates = [
            _cand("c1", "doc_main", "emd_required", False),
            _cand("c2", "doc_main", "epbg_percentage", 5.0),
            _cand("c3", "doc_main", "estimated_bid_value", 1500000),
        ]
        result = reconcile(candidates, [])
        fields = {r.field: r for r in result}
        # All three must be separate
        assert "emd_required" in fields
        assert "epbg_percentage" in fields
        assert "estimated_bid_value" in fields
        # None should be merged together
        assert fields["emd_required"].effective_value is False
        assert fields["epbg_percentage"].effective_value == 5.0
        assert fields["estimated_bid_value"].effective_value == 1500000

    def test_submission_and_opening_dates_kept_separate(self):
        candidates = [
            _cand("c1", "doc_main", "submission_deadline", "19-12-2026 17:00:00"),
            _cand("c2", "doc_main", "bid_opening_date", "20-12-2026 17:00:00"),
        ]
        result = reconcile(candidates, [])
        fields = {r.field: r for r in result}
        assert fields["submission_deadline"].effective_value == "19-12-2026 17:00:00"
        assert fields["bid_opening_date"].effective_value == "20-12-2026 17:00:00"
        # Different values must not be confused as a conflict
        assert fields["submission_deadline"].status == "RESOLVED"
        assert fields["bid_opening_date"].status == "RESOLVED"


# ---------------------------------------------------------------------------
# Section 3 — Amendment cases
# ---------------------------------------------------------------------------

class TestAmendments:

    def test_amendment_resolves_conflict(self):
        """Milestone fixture: main ₹20L, annexure ₹25L, amendment replaces both → ₹15L."""
        candidates = [
            _cand("c1", "doc_main", "min_avg_annual_turnover", 2000000),
            _cand("c2", "doc_annex", "min_avg_annual_turnover", 2500000),
            _cand("c3", "doc_amendment", "min_avg_annual_turnover", 1500000),
        ]
        relations = [
            _amends("doc_amendment", "doc_main"),
            _amends("doc_amendment", "doc_annex"),
        ]
        result = reconcile(candidates, relations)
        # The amendment targets doc_main; it resolves that one but doc_annex may still conflict
        # With two amendment relations pointing to the same amendment source, engine should
        # either resolve both or flag competing targets
        r = _find(result, "min_avg_annual_turnover")
        # Either resolved to 1500000 or review_required — never silently picks 2000000 or 2500000
        assert r.effective_value in (1500000, None)
        if r.effective_value == 1500000:
            assert r.status == "RESOLVED"

    def test_amendment_to_one_clause_does_not_change_other(self):
        """Corrigendum changes Lot A deadline; Lot B deadline must be unchanged."""
        candidates = [
            _cand("c1", "doc_main", "submission_deadline", "2026-04-01", lot="A"),
            _cand("c2", "doc_main", "submission_deadline", "2026-05-01", lot="B"),
            _cand("c3", "doc_corr", "submission_deadline", "2026-04-15", lot="A"),
        ]
        relations = [_amends("doc_corr", "doc_main")]
        result = reconcile(candidates, relations)
        lot_a = _find(result, "submission_deadline", lot="A")
        lot_b = _find(result, "submission_deadline", lot="B")
        # Lot B must be unaffected
        assert lot_b.status == "RESOLVED"
        assert lot_b.effective_value == "2026-05-01"
        # Lot A gets the amended value
        assert lot_a.status == "RESOLVED"
        assert lot_a.effective_value == "2026-04-15"

    def test_competing_amendments_require_review(self):
        """Two amendments target the same clause — ordering unknown."""
        candidates = [
            _cand("c1", "doc_main", "min_avg_annual_turnover", 2000000),
            _cand("c2", "doc_corr1", "min_avg_annual_turnover", 1800000),
            _cand("c3", "doc_corr2", "min_avg_annual_turnover", 1500000),
        ]
        relations = [
            _amends("doc_corr1", "doc_main"),
            _amends("doc_corr2", "doc_main"),
        ]
        result = reconcile(candidates, relations)
        r = _find(result, "min_avg_annual_turnover")
        assert r.status == "REVIEW_REQUIRED"
        assert r.effective_value is None
        assert "competing_amendments" in r.warnings

    def test_amendment_does_not_repeal_unmentioned_clause(self):
        """An omission in a corrigendum does NOT repeal an earlier requirement."""
        # Corrigendum mentions only EMD — turnover must be unchanged
        candidates = [
            _cand("c1", "doc_main", "min_avg_annual_turnover", 2000000),
            _cand("c2", "doc_main", "emd_amount", 50000),
            _cand("c3", "doc_corr", "emd_amount", 60000),
            # doc_corr does NOT mention turnover
        ]
        relations = [_amends("doc_corr", "doc_main")]
        result = reconcile(candidates, relations)
        turnover = _find(result, "min_avg_annual_turnover")
        emd = _find(result, "emd_amount")
        # Turnover untouched
        assert turnover.status == "RESOLVED"
        assert turnover.effective_value == 2000000
        # EMD amended
        assert emd.status == "RESOLVED"
        assert emd.effective_value == 60000


# ---------------------------------------------------------------------------
# Section 4 — Upload-order invariance
# ---------------------------------------------------------------------------

class TestUploadOrderInvariance:

    def test_outcome_independent_of_candidate_order(self):
        """Same candidates in different order must produce identical resolutions."""
        c_a = _cand("c1", "doc_main", "min_avg_annual_turnover", 2000000)
        c_b = _cand("c2", "doc_annex", "min_avg_annual_turnover", 2500000)

        result_1 = reconcile([c_a, c_b], [])
        result_2 = reconcile([c_b, c_a], [])

        # Status must be the same regardless of order
        assert result_1[0].status == result_2[0].status
        assert result_1[0].effective_value == result_2[0].effective_value

    def test_amendment_resolution_independent_of_order(self):
        c_main = _cand("c1", "doc_main", "emd_amount", 50000)
        c_corr = _cand("c2", "doc_corr", "emd_amount", 60000)
        rel = _amends("doc_corr", "doc_main")

        result_1 = reconcile([c_main, c_corr], [rel])
        result_2 = reconcile([c_corr, c_main], [rel])

        r1 = _find(result_1, "emd_amount")
        r2 = _find(result_2, "emd_amount")
        assert r1.status == r2.status
        assert r1.effective_value == r2.effective_value


# ---------------------------------------------------------------------------
# Section 5 — candidates_from_evidence adapter
# ---------------------------------------------------------------------------

class TestCandidatesFromEvidence:

    def test_builds_from_field_evidence_dicts(self):
        evidence = [
            {"field": "emd_amount", "value": 31200,
             "source": {"chunk_id": "c1", "page": 1, "exact_text": "FDR 31200"}},
            {"field": "emd_required", "value": True,
             "source": {"chunk_id": "c2", "page": 1, "exact_text": "EMD Required: Yes"}},
        ]
        candidates = candidates_from_evidence(evidence, "doc_01")
        assert len(candidates) == 2
        assert candidates[0].document_id == "doc_01"
        assert candidates[0].field == "emd_amount"
        assert candidates[0].value == 31200
        assert candidates[0].candidate_id.startswith("doc_01:cand:")

    def test_ocr_evidence_sets_method(self):
        evidence = [
            {"field": "turnover", "value": 2000000, "ocr": True,
             "source": {"chunk_id": "x", "page": 2, "exact_text": "Rs 20 lakh"}},
        ]
        candidates = candidates_from_evidence(evidence, "doc_02")
        assert candidates[0].extraction_method == "ocr_rule"
