"""Phase 4.1 regression tests reproducing the verified starting defects.

All tests use isolated temporary directories and SQLite databases.
"""
from __future__ import annotations

import time
from decimal import Decimal
from pathlib import Path

import fitz
import pytest

from tender_extraction.i18n import format_inr_gap, render_gap_message
from tender_extraction.reconciliation import Candidate, reconcile


def _make_text_pdf(path: Path, lines: list[str]) -> Path:
    doc = fitz.open()
    page = doc.new_page()
    y = 72
    for line in lines:
        page.insert_text((72, y), line, fontsize=11)
        y += 20
    doc.save(str(path))
    doc.close()
    return path


class TestFinancialAndReconciliationRegressions:
    def test_format_inr_gap_preserves_paise_in_both_languages(self):
        assert format_inr_gap(Decimal("500000.50")) == "₹5,00,000.50"
        assert format_inr_gap(Decimal("500000")) == "₹5,00,000"
        assert format_inr_gap(Decimal("-500000.50")) == "₹5,00,000.50"
        en = render_gap_message("gap.turnover_below", Decimal("500000.50"), "en")
        hi = render_gap_message("gap.turnover_below", Decimal("500000.50"), "hi")
        assert "₹5,00,000.50" in en
        assert "₹5,00,000.50" in hi

    def test_reconcile_mixed_none_and_explicit_scope_does_not_crash(self):
        c_unscoped = Candidate(
            candidate_id="c1",
            document_id="doc_1",
            field="submission_deadline",
            value="2026-12-19",
            lot=None,
            geographic_scope=None,
        )
        c_lot_a = Candidate(
            candidate_id="c2",
            document_id="doc_2",
            field="submission_deadline",
            value="2026-12-22",
            lot="Lot A",
            geographic_scope="Uttarakhand",
        )
        res_forward = reconcile([c_unscoped, c_lot_a], [])
        res_reverse = reconcile([c_lot_a, c_unscoped], [])
        assert len(res_forward) == 2
        assert len(res_reverse) == 2
        assert [(r.field, r.lot, r.effective_value) for r in res_forward] == [
            (r.field, r.lot, r.effective_value) for r in res_reverse
        ]


def test_two_pdf_quick_review_workflow_reproduction(tmp_path, monkeypatch):
    """Reproduce the original two-PDF package Quick review failure."""
    db_path = tmp_path / "nested" / "test.db"
    uploads_dir = tmp_path / "uploads"
    outputs_dir = tmp_path / "outputs"
    uploads_dir.mkdir()
    outputs_dir.mkdir()

    monkeypatch.setenv("TENDERAUDIT_DB", str(db_path))

    import storage.database as db_mod
    import api.tenders as tenders_mod
    from fastapi.testclient import TestClient
    import api.main as main_mod

    # Reset engine if already initialized
    if hasattr(db_mod, "reset_engine"):
        db_mod.reset_engine()
    else:
        db_mod._engine = None
        db_mod.SessionLocal = None

    monkeypatch.setattr(tenders_mod, "UPLOAD_DIR", uploads_dir)
    monkeypatch.setattr(tenders_mod, "OUTPUT_DIR", outputs_dir)

    pdf1 = _make_text_pdf(
        tmp_path / "main_bid.pdf",
        [
            "Bid Number : GEM/2026/B/9990001",
            "Minimum Average Annual Turnover of the bidder 20 Lakh",
            "Bid End Date/Time : 19-12-2026 17:00:00",
        ],
    )
    pdf2 = _make_text_pdf(
        tmp_path / "terms.pdf",
        [
            "Local office or branch in Dehradun.",
            "vehicle should have UK 07 registration",
        ],
    )

    with TestClient(main_mod.app) as client:
        pkg = client.post("/tenders", json={"title": "Two PDF test", "language": "hi"})
        assert pkg.status_code == 201
        pkg_id = pkg.json()["id"]

        with open(pdf1, "rb") as f1:
            r1 = client.post(f"/tenders/{pkg_id}/documents", files={"file": ("main_bid.pdf", f1, "application/pdf")})
        assert r1.status_code == 202
        with open(pdf2, "rb") as f2:
            r2 = client.post(f"/tenders/{pkg_id}/documents", files={"file": ("terms.pdf", f2, "application/pdf")})
        assert r2.status_code == 202

        run_resp = client.post(f"/tenders/{pkg_id}/runs", json={"mode": "quick", "language": "hi"})
        assert run_resp.status_code == 202
        run_id = run_resp.json()["run_id"]

        deadline = time.time() + 10.0
        status_data = None
        while time.time() < deadline:
            poll = client.get(f"/tenders/{pkg_id}/runs/{run_id}")
            assert poll.status_code == 200
            status_data = poll.json()
            if status_data["status"] in ("done", "failed", "cancelled"):
                break
            time.sleep(0.1)

        assert status_data is not None
        assert status_data["status"] == "done", f"Run failed: {status_data}"

        report_resp = client.get(f"/tenders/{pkg_id}/runs/{run_id}/report")
        assert report_resp.status_code == 200
        report = report_resp.json()
        evidence_docs = {e.get("document_id") for e in report["evidence"]}
        assert len(evidence_docs) == 2
        fields = {e["field"] for e in report["evidence"]}
        assert "tender_id" in fields
        assert "local_office" in fields
