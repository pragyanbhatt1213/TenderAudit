"""Phase 4.3 comprehensive test suite: amendment extraction, resolution engine,
human review workflows, checklist carry-forward, real GeM PDFs, and restart recovery.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import fitz
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import api.main as main_mod
import api.tenders as tenders_mod
import storage.database as db_mod
from tender_extraction.amendment_extractor import (
    RevisionInstruction,
    extract_amendments_for_document,
    extract_amendments_from_text,
)
from tender_extraction.reconciliation import Candidate, resolve_package


def _setup_env(tmp_path: Path, monkeypatch) -> Path:
    db_path = tmp_path / "phase43_test.db"
    up_dir = tmp_path / "uploads"
    out_dir = tmp_path / "outputs"
    up_dir.mkdir(exist_ok=True)
    out_dir.mkdir(exist_ok=True)
    monkeypatch.setenv("TENDERAUDIT_DB", str(db_path))
    monkeypatch.setenv("TENDERAUDIT_POLL_SECONDS", "0.05")
    monkeypatch.setattr(tenders_mod, "UPLOAD_DIR", up_dir)
    monkeypatch.setattr(tenders_mod, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(tenders_mod, "POLL_INTERVAL_SECONDS", 0.05)
    db_mod.reset_engine()
    return db_path


def _make_pdf_bytes(lines: list[str]) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    y = 72
    for line in lines:
        page.insert_text((72, y), line, fontsize=11)
        y += 18
    return doc.tobytes()


def _poll(client: TestClient, pkg_id: str, run_id: str, timeout: float = 25.0) -> dict:
    import time
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/tenders/{pkg_id}/runs/{run_id}")
        assert r.status_code == 200
        d = r.json()
        if d["status"] in ("done", "failed", "cancelled"):
            return d
        time.sleep(0.05)
    pytest.fail(f"Run {run_id} timed out")


def _by_field(resolutions, field, lot=None, subject="bidder"):
    matches = [
        r for r in resolutions
        if r.field == field and r.lot == lot and r.subject == subject
    ]
    assert matches, f"No resolution for field={field}, lot={lot}, subject={subject}"
    return matches[0]


# ===========================================================================
# 1. Pure Resolution Engine & Amendment Extractor Matrix (4.3H)
# ===========================================================================

class TestPhase4_3ResolutionMatrix:

    def test_simple_explicit_replacement(self):
        c_base = Candidate("c1", "doc_base", "submission_deadline", "2026-06-01", "01-06-2026")
        inst = RevisionInstruction(
            instruction_id="i1",
            source_doc_id="doc_corr1",
            source_doc_name="Corrigendum_1.pdf",
            field="submission_deadline",
            old_value="2026-06-01",
            new_value="2026-06-15",
            old_raw_text="01-06-2026",
            new_raw_text="15-06-2026",
            operation="replace",
            amendment_number="1",
            issue_date="2026-05-20",
        )
        res = resolve_package([c_base], [inst])
        r = _by_field(res, "submission_deadline")
        assert r.status == "RESOLVED"
        assert r.disposition == "amended"
        assert r.effective_value == "2026-06-15"
        assert r.effective_raw_text == "15-06-2026"
        assert r.blocking is False
        assert "i1" in r.applied_instruction_ids

    def test_chained_amendments_order_independent(self):
        c_base = Candidate("c1", "doc_base", "emd_amount", 50000, "₹50,000", unit="INR")
        i1 = RevisionInstruction(
            instruction_id="i1",
            source_doc_id="doc_c1",
            field="emd_amount",
            old_value=50000,
            new_value=40000,
            old_raw_text="₹50,000",
            new_raw_text="₹40,000",
            operation="replace",
            amendment_number="1",
            issue_date="2026-05-05",
        )
        i2 = RevisionInstruction(
            instruction_id="i2",
            source_doc_id="doc_c2",
            field="emd_amount",
            old_value=40000,
            new_value=30000,
            old_raw_text="₹40,000",
            new_raw_text="₹30,000",
            operation="replace",
            amendment_number="2",
            issue_date="2026-05-10",
            predecessor_amendment="1",
        )

        res_fwd = resolve_package([c_base], [i1, i2])
        res_rev = resolve_package([c_base], [i2, i1])

        for res in (res_fwd, res_rev):
            r = _by_field(res, "emd_amount")
            assert r.status == "RESOLVED"
            assert r.disposition == "amended"
            assert r.effective_value == 30000
            assert r.effective_raw_text == "₹30,000"
            assert r.applied_instruction_ids == ["i1", "i2"]
            assert r.blocking is False

    def test_competing_amendments_block_decision(self):
        c_base = Candidate("c1", "doc_base", "emd_amount", 50000, "₹50,000", unit="INR")
        i1 = RevisionInstruction(
            instruction_id="i1",
            source_doc_id="doc_c1",
            field="emd_amount",
            old_value=50000,
            new_value=40000,
            new_raw_text="₹40,000",
            operation="replace",
            amendment_number="1",
        )
        i2 = RevisionInstruction(
            instruction_id="i2",
            source_doc_id="doc_c2",
            field="emd_amount",
            old_value=50000,
            new_value=60000,
            new_raw_text="₹60,000",
            operation="replace",
            amendment_number="2",
        )
        res = resolve_package([c_base], [i1, i2])
        r = _by_field(res, "emd_amount")
        assert r.status in ("CONFLICT", "REVIEW_REQUIRED")
        assert r.blocking is True
        assert set(r.pending_instruction_ids) == {"i1", "i2"}

    def test_partial_revision_with_two_base_clauses_still_blocks(self):
        c_main = Candidate("c_main", "doc_main", "min_avg_annual_turnover", 2000000, "₹20,00,000", unit="INR")
        c_annex = Candidate("c_annex", "doc_annex", "min_avg_annual_turnover", 2500000, "₹25,00,000", unit="INR")
        inst = RevisionInstruction(
            instruction_id="i_partial",
            source_doc_id="doc_c1",
            field="min_avg_annual_turnover",
            old_value=2000000,
            new_value=1500000,
            old_raw_text="₹20,00,000",
            new_raw_text="₹15,00,000",
            operation="replace",
            amendment_number="1",
        )
        res = resolve_package([c_main, c_annex], [inst])
        r = _by_field(res, "min_avg_annual_turnover")
        assert r.status == "CONFLICT"
        assert r.blocking is True
        # c_main was replaced by 15L, but c_annex (25L) remains un-superseded -> conflict!
        assert "c_annex" in r.current_candidate_ids

    def test_explicit_replacement_of_both_clauses_resolves(self):
        c_main = Candidate("c_main", "doc_main", "min_avg_annual_turnover", 2000000, "₹20,00,000", unit="INR")
        c_annex = Candidate("c_annex", "doc_annex", "min_avg_annual_turnover", 2500000, "₹25,00,000", unit="INR")
        inst = RevisionInstruction(
            instruction_id="i_all",
            source_doc_id="doc_c1",
            field="min_avg_annual_turnover",
            new_value=1800000,
            new_raw_text="₹18,00,000",
            operation="supersede",
            replaces_all_prior=True,
            amendment_number="1",
        )
        res = resolve_package([c_main, c_annex], [inst])
        r = _by_field(res, "min_avg_annual_turnover")
        assert r.status == "RESOLVED"
        assert r.effective_value == 1800000
        assert r.blocking is False
        assert set(r.superseded_candidate_ids) == {"c_main", "c_annex"}

    def test_lot_and_subject_boundaries(self):
        c_lot_a = Candidate("ca", "doc1", "emd_amount", 10000, "₹10,000", lot="Lot A")
        c_lot_b = Candidate("cb", "doc1", "emd_amount", 25000, "₹25,000", lot="Lot B")
        c_bidder = Candidate("c_bid", "doc1", "min_avg_annual_turnover", 5000000, "₹50,00,000", subject="bidder")
        c_oem = Candidate("c_oem", "doc1", "min_avg_annual_turnover", 50000000, "₹5,00,00,000", subject="oem")
        inst_lot_a = RevisionInstruction(
            instruction_id="ia",
            source_doc_id="doc_c1",
            field="emd_amount",
            old_value=10000,
            new_value=12000,
            new_raw_text="₹12,000",
            lot="Lot A",
            operation="replace",
        )
        res = resolve_package([c_lot_a, c_lot_b, c_bidder, c_oem], [inst_lot_a])
        r_a = _by_field(res, "emd_amount", lot="Lot A")
        r_b = _by_field(res, "emd_amount", lot="Lot B")
        r_bid = _by_field(res, "min_avg_annual_turnover", subject="bidder")
        r_oem = _by_field(res, "min_avg_annual_turnover", subject="oem")
        assert r_a.effective_value == 12000 and r_a.status == "RESOLVED"
        assert r_b.effective_value == 25000 and r_b.disposition == "unchanged"
        assert r_bid.effective_value == 5000000 and not r_bid.blocking
        assert r_oem.effective_value == 50000000 and not r_oem.blocking

    def test_deletion_vs_omission(self):
        c_emd = Candidate("c1", "doc1", "emd_amount", 30000, "₹30,000")
        c_exp = Candidate("c2", "doc1", "min_experience_years", 3, "3 Years")
        # Corrigendum deletes emd_amount explicitly, says nothing about min_experience_years
        inst_del = RevisionInstruction(
            instruction_id="idel",
            source_doc_id="doc_c1",
            field="emd_amount",
            old_value=30000,
            new_value=None,
            operation="delete",
        )
        res = resolve_package([c_emd, c_exp], [inst_del])
        r_emd = _by_field(res, "emd_amount")
        r_exp = _by_field(res, "min_experience_years")
        assert r_emd.status == "WITHDRAWN"
        assert r_emd.disposition == "withdrawn"
        assert r_emd.effective_value is None
        # Omitted requirement stays intact!
        assert r_exp.status == "RESOLVED"
        assert r_exp.effective_value == 3

    def test_graph_cycle_blocks(self):
        c_base = Candidate("c1", "doc1", "emd_amount", 50000, "₹50,000")
        i1 = RevisionInstruction(
            instruction_id="i1",
            source_doc_id="doc_c1",
            field="emd_amount",
            old_value=50000,
            new_value=40000,
            operation="replace",
            amendment_number="1",
            predecessor_amendment="2",
        )
        i2 = RevisionInstruction(
            instruction_id="i2",
            source_doc_id="doc_c2",
            field="emd_amount",
            old_value=40000,
            new_value=50000,
            operation="replace",
            amendment_number="2",
            predecessor_amendment="1",
        )
        res = resolve_package([c_base], [i1, i2])
        r = _by_field(res, "emd_amount")
        assert r.status in ("CONFLICT", "REVIEW_REQUIRED")
        assert r.blocking is True

    def test_en_and_hi_amendment_extraction(self):
        en_text = (
            "Corrigendum No. 1 dated 20-05-2026\n"
            "Clause 4.2: EMD Amount — For Rs. 50,000 read Rs. 35,000.\n"
        )
        hi_text = (
            "शुद्धि पत्र 2\n"
            "बयाना राशि (EMD): ₹35,000 के स्थान पर ₹25,000 पढ़ा जाए।\n"
        )
        en_insts = extract_amendments_from_text(en_text, document_id="doc_c1", document_name="Corr1.pdf")
        hi_insts = extract_amendments_from_text(hi_text, document_id="doc_c2", document_name="Corr2.pdf")
        assert any(i.field == "emd_amount" and i.new_value == 35000 for i in en_insts)
        assert any(i.field == "emd_amount" and i.new_value == 25000 for i in hi_insts)


# ===========================================================================
# 2. HTTP API, Human Review, Real GeM PDFs & Restart Recovery (4.3E & 4.3H)
# ===========================================================================

class TestPhase4_3WorkflowIntegration:

    def test_human_review_lifecycle_optimistic_lock_idempotency_revert_and_reopen(self, tmp_path, monkeypatch):
        _setup_env(tmp_path, monkeypatch)
        pdf1 = _make_pdf_bytes(["Bid Number : GEM/2026/B/7777777", "EMD Details : Required : No"])
        pdf2 = _make_pdf_bytes(["EMD Amount in INR : 45,000"])

        with TestClient(main_mod.app) as client:
            pkg_id = client.post("/tenders", json={"title": "Review Flow"}).json()["id"]
            assert client.post(f"/tenders/{pkg_id}/documents", files={"file": ("d1.pdf", pdf1, "application/pdf")}).status_code == 202
            assert client.post(f"/tenders/{pkg_id}/documents", files={"file": ("d2.pdf", pdf2, "application/pdf")}).status_code == 202

            run_id = client.post(f"/tenders/{pkg_id}/runs", json={"mode": "quick"}).json()["run_id"]
            assert _poll(client, pkg_id, run_id)["status"] == "done"

            rep_before = client.get(f"/tenders/{pkg_id}/runs/{run_id}/report").json()
            assert rep_before["review_status"] == "blocked"
            conflicts = client.get(f"/tenders/{pkg_id}/runs/{run_id}/conflicts").json()
            assert len(conflicts["conflicts"]) >= 1
            target = conflicts["conflicts"][0]
            assert target["blocking"] is True
            target_key = target["target_key"]
            alt_id = target["alternatives"][0]["candidate_id"]
            rev = conflicts["report_revision"]

            # Rationale required
            bad = client.post(f"/tenders/{pkg_id}/runs/{run_id}/reviews", json={
                "target_key": target_key,
                "action": "select_candidate",
                "selected_candidate_id": alt_id,
                "rationale": "   ",
                "expected_revision": rev,
            })
            assert bad.status_code == 422

            # Stale revision -> HTTP 409
            stale = client.post(f"/tenders/{pkg_id}/runs/{run_id}/reviews", json={
                "target_key": target_key,
                "action": "select_candidate",
                "selected_candidate_id": alt_id,
                "rationale": "Verified with buyer",
                "expected_revision": rev + 99,
            })
            assert stale.status_code == 409

            # Valid resolution with idempotency key for all open conflicts
            cur_rev = rev
            last_target_key = target_key
            last_alt_id = alt_id
            for idx_c, c_item in enumerate(c_list := conflicts["conflicts"]):
                t_key = c_item["target_key"]
                a_id = c_item["alternatives"][0]["candidate_id"]
                last_target_key = t_key
                last_alt_id = a_id
                ok = client.post(f"/tenders/{pkg_id}/runs/{run_id}/reviews", json={
                    "target_key": t_key,
                    "action": "select_candidate",
                    "selected_candidate_id": a_id,
                    "rationale": "Confirmed via GeM ATC clause",
                    "expected_revision": cur_rev,
                    "idempotency_key": f"idem-resolve-{idx_c}",
                })
                assert ok.status_code in (200, 201)
                d_ok = ok.json()
                cur_rev = d_ok["report_revision"]
            assert d_ok["review_status"] == "ready"
            new_rev = cur_rev

            # Idempotent replay of the last resolution returns its revision without duplicating event
            replay = client.post(f"/tenders/{pkg_id}/runs/{run_id}/reviews", json={
                "target_key": last_target_key,
                "action": "select_candidate",
                "selected_candidate_id": last_alt_id,
                "rationale": "Confirmed via GeM ATC clause",
                "expected_revision": new_rev - 1,
                "idempotency_key": f"idem-resolve-{len(c_list) - 1}",
            })
            assert replay.status_code in (200, 201)
            assert replay.json()["report_revision"] == new_rev

            # Reversal re-opens conflict
            reverted = client.post(f"/tenders/{pkg_id}/runs/{run_id}/reviews", json={
                "target_key": last_target_key,
                "action": "revert",
                "rationale": "Need further buyer clarification",
                "expected_revision": new_rev,
            })
            assert reverted.status_code in (200, 201)
            assert reverted.json()["review_status"] == "blocked"

    def test_real_gem_pdfs_with_synthetic_corrigendum_bilingual_and_restart_recovery(self, tmp_path, monkeypatch):
        db_path = _setup_env(tmp_path, monkeypatch)
        gem1 = ROOT / "frontend" / "public" / "demo" / "GeM-Bidding-10262878.pdf"
        gem2 = ROOT / "frontend" / "public" / "demo" / "78.pdf"
        assert gem1.is_file() and gem2.is_file()

        corr_pdf = _make_pdf_bytes([
            "Corrigendum No. 1",
            "Bid End Date/Time : For 31-12-2026 read 15-01-2027",
            "EMD Amount in INR : For Rs. 50,000 read Rs. 25,000",
        ])

        with TestClient(main_mod.app) as client:
            pkg_id = client.post("/tenders", json={"title": "GeM Real + Corrigendum", "default_mode": "quick"}).json()["id"]
            assert client.post(f"/tenders/{pkg_id}/documents", files={"file": ("GeM-Bidding-10262878.pdf", gem1.read_bytes(), "application/pdf")}).status_code == 202
            assert client.post(f"/tenders/{pkg_id}/documents", files={"file": ("78.pdf", gem2.read_bytes(), "application/pdf")}).status_code == 202
            assert client.post(f"/tenders/{pkg_id}/documents", files={"file": ("Corrigendum_1.pdf", corr_pdf, "application/pdf")}).status_code == 202

            run_id = client.post(f"/tenders/{pkg_id}/runs", json={"mode": "quick"}).json()["run_id"]
            assert _poll(client, pkg_id, run_id)["status"] == "done"

            rep_en = client.get(f"/tenders/{pkg_id}/runs/{run_id}/report?language=en").json()
            rep_hi = client.get(f"/tenders/{pkg_id}/runs/{run_id}/report?language=hi").json()
            assert rep_en["coverage"]["decision_allowed"] is False
            assert rep_en["amendment_coverage"]["instructions_extracted"] >= 1

            # Financial amounts identical between EN and HI
            assert rep_en["emd_and_exemptions"]["emd_amount"] == rep_hi["emd_and_exemptions"]["emd_amount"]
            assert rep_en["eligibility_criteria"] == rep_hi["eligibility_criteria"]

            changes = client.get(f"/tenders/{pkg_id}/runs/{run_id}/changes").json()
            assert "replacements" in changes and "additions" in changes
            assert len(changes["instructions"]) >= 1

            # Toggle checklist item, then run a second analysis and verify carry-forward
            items = rep_en["checklist"]
            assert len(items) >= 1
            first_item = items[0]
            assert client.patch(
                f"/tenders/{pkg_id}/runs/{run_id}/checklist/{first_item['id']}",
                json={"completed": True, "notes": "Checked in run 1"},
            ).status_code == 200

            run2_id = client.post(f"/tenders/{pkg_id}/runs", json={"mode": "quick"}).json()["run_id"]
            assert _poll(client, pkg_id, run2_id)["status"] == "done"
            rep2 = client.get(f"/tenders/{pkg_id}/runs/{run2_id}/report").json()
            matched = [it for it in rep2["checklist"] if it["item_key"] == first_item["item_key"] and it["label"] == first_item["label"]]
            assert matched and matched[0]["completed"] is True

        # Simulate full backend restart by resetting SQLAlchemy engine against the same SQLite file
        db_mod.reset_engine()
        with TestClient(main_mod.app) as client_restarted:
            pkg_after = client_restarted.get(f"/tenders/{pkg_id}").json()
            assert pkg_after["default_mode"] == "quick"
            rep_after = client_restarted.get(f"/tenders/{pkg_id}/runs/{run_id}/report").json()
            assert rep_after["run_id"] == run_id
            assert rep_after["emd_and_exemptions"] == rep_en["emd_and_exemptions"]
