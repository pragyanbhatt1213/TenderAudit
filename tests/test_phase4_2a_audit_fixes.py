"""Milestone 4.2A regression tests reproducing the Phase 4.1 independent audit findings."""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import fitz
import pytest
from fastapi.testclient import TestClient

import api.main as main_mod
import api.tenders as tenders_mod
import storage.database as db_mod
from storage.repository import ChecklistRepo, PackageRepo, RunRepo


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


def _setup_env(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "data" / "tenderaudit.db"
    uploads = tmp_path / "uploads"
    outputs = tmp_path / "outputs"
    uploads.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TENDERAUDIT_DB", str(db_path))
    monkeypatch.setenv("TENDERAUDIT_POLL_SECONDS", "0.05")
    db_mod.reset_engine()
    monkeypatch.setattr(tenders_mod, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(tenders_mod, "OUTPUT_DIR", outputs)
    monkeypatch.setattr(tenders_mod, "POLL_INTERVAL_SECONDS", 0.05)
    return db_path, uploads, outputs


def _poll(client: TestClient, pkg_id: str, run_id: str, timeout: float = 15.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/tenders/{pkg_id}/runs/{run_id}")
        assert r.status_code == 200
        d = r.json()
        if d["status"] in ("done", "failed", "cancelled"):
            return d
        time.sleep(0.05)
    pytest.fail(f"Run {run_id} timed out")


class TestAuditFindings4_2A:

    @pytest.mark.parametrize("reverse_order", [False, True])
    def test_1_contradictory_deposit_terms_block_and_retain_both(self, tmp_path, monkeypatch, reverse_order):
        _setup_env(tmp_path, monkeypatch)
        p_no = _make_text_pdf(tmp_path / "no_emd.pdf", [
            "Notice Inviting Tender",
            "EMD Details : Required : No",
            "Bid Number : GEM/2026/B/1000001",
        ])
        p_amt = _make_text_pdf(tmp_path / "amt_emd.pdf", [
            "Financial Terms",
            "EMD Amount in INR : 32,000",
        ])
        files = [("no_emd.pdf", p_no), ("amt_emd.pdf", p_amt)]
        if reverse_order:
            files.reverse()

        with TestClient(main_mod.app) as client:
            pkg_id = client.post("/tenders", json={"title": "EMD Conflict"}).json()["id"]
            for name, p in files:
                assert client.post(
                    f"/tenders/{pkg_id}/documents",
                    files={"file": (name, p.read_bytes(), "application/pdf")},
                ).status_code == 202
            run_id = client.post(f"/tenders/{pkg_id}/runs", json={"mode": "quick"}).json()["run_id"]
            assert _poll(client, pkg_id, run_id)["status"] == "done"

            rep = client.get(f"/tenders/{pkg_id}/runs/{run_id}/report").json()
            emd_sec = rep.get("emd_and_exemptions") or {}
            assert emd_sec.get("emd_required") is None
            assert emd_sec.get("emd_amount") is None
            res_map = {r["field"]: r for r in rep["resolutions"]}
            assert res_map["emd_required"]["status"] == "CONFLICT"
            assert res_map["emd_amount"]["status"] == "CONFLICT"
            ev_fields = {e["field"] for e in rep["evidence"]}
            assert "emd_required" in ev_fields and "emd_amount" in ev_fields

    def test_2_hindi_checklist_items_not_collapsed_and_no_scalar_conflict(self, tmp_path, monkeypatch):
        _setup_env(tmp_path, monkeypatch)
        pdf = _make_text_pdf(tmp_path / "terms.pdf", [
            "Checklist of required documents:",
            "1. PAN Card",
            "2. GST Registration",
            "3. PAN Card",
        ])
        with TestClient(main_mod.app) as client:
            pkg_id = client.post("/tenders", json={"title": "Checklist"}).json()["id"]
            client.post(f"/tenders/{pkg_id}/documents", files={"file": ("terms.pdf", pdf.read_bytes(), "application/pdf")})
            run_id = client.post(f"/tenders/{pkg_id}/runs", json={"mode": "quick"}).json()["run_id"]
            assert _poll(client, pkg_id, run_id)["status"] == "done"
            rep = client.get(f"/tenders/{pkg_id}/runs/{run_id}/report").json()
            # 'document' must NOT appear as a scalar CONFLICT in resolutions
            doc_res = [r for r in rep["resolutions"] if r["field"] == "document"]
            assert all(r["status"] != "CONFLICT" for r in doc_res)
            assert len(rep["checklist"]) == 2

        # Distinct Hindi-only obligations must produce distinct stable keys
        k1 = tenders_mod._checklist_item_key("doc1", "पैन कार्ड की प्रति")
        k2 = tenders_mod._checklist_item_key("doc1", "जीएसटी पंजीकरण प्रमाणपत्र")
        assert k1 != k2

    def test_3_empty_evidence_pdf_marks_partial_and_warns(self, tmp_path, monkeypatch):
        _setup_env(tmp_path, monkeypatch)
        pdf = _make_text_pdf(tmp_path / "unrelated.pdf", [
            "This is a general office memo with no procurement clauses.",
            "Please keep the conference room tidy after meetings.",
        ])
        with TestClient(main_mod.app) as client:
            pkg_id = client.post("/tenders", json={"title": "Empty"}).json()["id"]
            client.post(f"/tenders/{pkg_id}/documents", files={"file": ("unrelated.pdf", pdf.read_bytes(), "application/pdf")})
            run_id = client.post(f"/tenders/{pkg_id}/runs", json={"mode": "quick"}).json()["run_id"]
            assert _poll(client, pkg_id, run_id)["status"] == "done"
            rep = client.get(f"/tenders/{pkg_id}/runs/{run_id}/report").json()
            assert rep["coverage"]["status"] != "complete"
            assert rep["coverage"]["decision_allowed"] is False
            assert any("no recognized" in n.lower() or "कोई मान्यता" in n for n in rep["review_notes"])

    def test_4_checklist_update_scoped_by_package_and_run(self, tmp_path, monkeypatch):
        _setup_env(tmp_path, monkeypatch)
        db_mod.bootstrap_database()
        try:
            with db_mod.session_scope() as s:
                p1 = PackageRepo.create(s, title="P1")
                p2 = PackageRepo.create(s, title="P2")
                s.flush()
                r1 = RunRepo.create(s, package_id=p1.id, mode="quick")
                r2 = RunRepo.create(s, package_id=p1.id, mode="quick")
                s.flush()
                item = ChecklistRepo.upsert(s, package_id=p1.id, run_id=r1.id, item_key="k1", label="PAN")
                s.commit()
                p1_id, p2_id, r1_id, r2_id, item_id = p1.id, p2.id, r1.id, r2.id, item.id

            with TestClient(main_mod.app) as client:
                # Wrong package
                assert client.patch(f"/tenders/{p2_id}/runs/{r1_id}/checklist/{item_id}", json={"completed": True}).status_code == 404
                # Wrong run
                assert client.patch(f"/tenders/{p1_id}/runs/{r2_id}/checklist/{item_id}", json={"completed": True}).status_code == 404

            with db_mod.session_scope() as s:
                items = ChecklistRepo.list_for_run(s, p1_id, r1_id)
                assert items[0].completed is False
        finally:
            db_mod.reset_engine()

    def test_6a_older_recovered_run_cannot_replace_newer_latest_run(self, tmp_path, monkeypatch):
        _setup_env(tmp_path, monkeypatch)
        db_mod.bootstrap_database()
        try:
            with db_mod.session_scope() as s:
                pkg = PackageRepo.create(s, title="Order")
                s.flush()
                r_old = RunRepo.create(s, package_id=pkg.id, mode="quick")
                r_old.created_at = "2026-12-01T00:00:00+00:00"
                r_new = RunRepo.create(s, package_id=pkg.id, mode="quick")
                r_new.created_at = "2026-12-02T00:00:00+00:00"
                s.flush()
                PackageRepo.update_latest_run(s, pkg.id, r_new.id)
                s.commit()
                pkg_id, old_id, new_id = pkg.id, r_old.id, r_new.id

            with db_mod.session_scope() as s:
                PackageRepo.update_latest_run(s, pkg_id, old_id)
                s.commit()
                assert PackageRepo.get(s, pkg_id).latest_run_id == new_id
        finally:
            db_mod.reset_engine()

    def test_6b_idempotency_key_conflict_on_different_mode_or_manifest(self, tmp_path, monkeypatch):
        _setup_env(tmp_path, monkeypatch)
        pdf = _make_text_pdf(tmp_path / "p.pdf", ["Bid Number : GEM/2026/B/1234567"])
        with TestClient(main_mod.app) as client:
            pkg_id = client.post("/tenders", json={"title": "Idem"}).json()["id"]
            client.post(f"/tenders/{pkg_id}/documents", files={"file": ("p.pdf", pdf.read_bytes(), "application/pdf")})
            r1 = client.post(f"/tenders/{pkg_id}/runs", json={"mode": "quick", "idempotency_key": "k-1"})
            assert r1.status_code == 202
            r2 = client.post(f"/tenders/{pkg_id}/runs", json={"mode": "full", "idempotency_key": "k-1"})
            assert r2.status_code == 409

    def test_6c_near_match_unversioned_schema_rejected_without_data_loss(self, tmp_path, monkeypatch):
        db_path = tmp_path / "near_match.db"
        conn = sqlite3.connect(str(db_path))
        # Missing foreign keys and missing uq_package_file / ix_stored_files_sha256
        conn.executescript("""
            CREATE TABLE stored_files (id TEXT PRIMARY KEY, storage_key TEXT, sha256 TEXT, byte_count INT, media_type TEXT, created_at TEXT);
            CREATE TABLE tender_packages (id TEXT PRIMARY KEY, title TEXT, bid_reference TEXT, language TEXT, lifecycle_state TEXT, latest_run_id TEXT, created_at TEXT, updated_at TEXT);
            CREATE TABLE package_documents (id TEXT PRIMARY KEY, package_id TEXT, stored_file_id TEXT, display_name TEXT, relative_path TEXT, archive_lineage TEXT, role TEXT, role_source TEXT, included INT, identity_warnings TEXT, created_at TEXT, updated_at TEXT);
            CREATE TABLE run_records (id TEXT PRIMARY KEY, package_id TEXT, mode TEXT, input_manifest TEXT, status TEXT, progress INT, progress_message TEXT, attempt_count INT, error_detail TEXT, result_path TEXT, heartbeat_at TEXT, started_at TEXT, ended_at TEXT, created_at TEXT, language TEXT);
            CREATE TABLE checklist_items (id TEXT PRIMARY KEY, package_id TEXT, run_id TEXT, item_key TEXT, label TEXT, completed INT, notes TEXT, evidence_ref TEXT, updated_at TEXT);
            INSERT INTO tender_packages (id, title) VALUES ('keep1', 'Keep');
        """)
        conn.close()
        monkeypatch.setenv("TENDERAUDIT_DB", str(db_path))
        db_mod.reset_engine()
        try:
            with pytest.raises(db_mod.DatabaseMigrationError):
                db_mod.bootstrap_database()
        finally:
            db_mod.reset_engine()
