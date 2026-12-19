"""Comprehensive Phase 4.1 reliability, migration, worker, and integration tests.

Every test uses an isolated temporary directory and temporary SQLite database.
"""
from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import fitz
import pytest
from fastapi.testclient import TestClient

import api.main as main_mod
import api.tenders as tenders_mod
import storage.database as db_mod
from storage.repository import DocumentRepo, PackageRepo, RunRepo
from tender_extraction.i18n import format_inr_gap, render_gap_message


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


def _setup_isolated_env(tmp_path: Path, monkeypatch, db_name: str = "app/data/tenderaudit.db"):
    db_path = tmp_path / db_name
    uploads_dir = tmp_path / "uploads"
    outputs_dir = tmp_path / "outputs"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("TENDERAUDIT_DB", str(db_path))
    monkeypatch.setenv("TENDERAUDIT_POLL_SECONDS", "0.05")
    db_mod.reset_engine()

    monkeypatch.setattr(tenders_mod, "UPLOAD_DIR", uploads_dir)
    monkeypatch.setattr(tenders_mod, "OUTPUT_DIR", outputs_dir)
    monkeypatch.setattr(tenders_mod, "POLL_INTERVAL_SECONDS", 0.05)
    return db_path, uploads_dir, outputs_dir


def _poll_until_terminal(client: TestClient, pkg_id: str, run_id: str, timeout: float = 15.0) -> dict:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        r = client.get(f"/tenders/{pkg_id}/runs/{run_id}")
        assert r.status_code == 200
        last = r.json()
        if last["status"] in ("done", "failed", "cancelled"):
            return last
        time.sleep(0.05)
    pytest.fail(f"Run {run_id} did not reach terminal state within {timeout}s; last={last}")


# ---------------------------------------------------------------------------
# Workstream 1 — Database initialization & migration safety
# ---------------------------------------------------------------------------

class TestDatabaseBootstrap:

    def test_fresh_nested_path_and_idempotent_second_upgrade(self, tmp_path, monkeypatch):
        db_path = tmp_path / "deep" / "nested dir" / "tenderaudit.db"
        monkeypatch.setenv("TENDERAUDIT_DB", str(db_path))
        db_mod.reset_engine()
        try:
            assert db_mod.bootstrap_database() == "upgraded_fresh"
            assert db_path.is_file()
            assert db_mod.bootstrap_database() == "current"
        finally:
            db_mod.reset_engine()

    def test_compatible_unversioned_schema_adopted_with_backup_and_data_preserved(self, tmp_path, monkeypatch):
        db_path = tmp_path / "legacy_unversioned.db"
        monkeypatch.setenv("TENDERAUDIT_DB", str(db_path))
        db_mod.reset_engine()

        # Build baseline schema without alembic_version (simulating pre-Alembic create_all)
        raw_conn = sqlite3.connect(str(db_path))
        raw_conn.executescript("""
                CREATE TABLE stored_files (
                    id VARCHAR(32) PRIMARY KEY, storage_key VARCHAR(512) NOT NULL UNIQUE,
                    sha256 VARCHAR(64) NOT NULL, byte_count INTEGER NOT NULL,
                    media_type VARCHAR(128), created_at VARCHAR(32) NOT NULL
                );
                CREATE INDEX ix_stored_files_sha256 ON stored_files (sha256);
                CREATE TABLE tender_packages (
                    id VARCHAR(32) PRIMARY KEY, title TEXT, bid_reference VARCHAR(200),
                    language VARCHAR(10) NOT NULL, lifecycle_state VARCHAR(32) NOT NULL,
                    latest_run_id VARCHAR(32), created_at VARCHAR(32) NOT NULL,
                    updated_at VARCHAR(32) NOT NULL,
                    FOREIGN KEY(latest_run_id) REFERENCES run_records(id)
                );
                CREATE TABLE package_documents (
                    id VARCHAR(32) PRIMARY KEY, package_id VARCHAR(32) NOT NULL,
                    stored_file_id VARCHAR(32) NOT NULL, display_name TEXT NOT NULL,
                    relative_path TEXT, archive_lineage TEXT, role VARCHAR(64) NOT NULL,
                    role_source VARCHAR(32) NOT NULL, included BOOLEAN NOT NULL,
                    identity_warnings TEXT, created_at VARCHAR(32) NOT NULL,
                    updated_at VARCHAR(32) NOT NULL,
                    FOREIGN KEY(package_id) REFERENCES tender_packages(id),
                    FOREIGN KEY(stored_file_id) REFERENCES stored_files(id),
                    CONSTRAINT uq_package_file UNIQUE (package_id, stored_file_id)
                );
                CREATE TABLE run_records (
                    id VARCHAR(32) PRIMARY KEY, package_id VARCHAR(32) NOT NULL,
                    mode VARCHAR(32) NOT NULL, input_manifest TEXT,
                    status VARCHAR(32) NOT NULL, progress INTEGER NOT NULL,
                    progress_message TEXT, attempt_count INTEGER NOT NULL,
                    error_detail TEXT, result_path TEXT, heartbeat_at VARCHAR(32),
                    started_at VARCHAR(32), ended_at VARCHAR(32),
                    created_at VARCHAR(32) NOT NULL, language VARCHAR(10) NOT NULL,
                    FOREIGN KEY(package_id) REFERENCES tender_packages(id)
                );
                CREATE TABLE checklist_items (
                    id VARCHAR(32) PRIMARY KEY, package_id VARCHAR(32) NOT NULL,
                    run_id VARCHAR(32), item_key VARCHAR(256) NOT NULL,
                    label TEXT NOT NULL, completed BOOLEAN NOT NULL,
                    notes TEXT, evidence_ref TEXT, updated_at VARCHAR(32) NOT NULL,
                    FOREIGN KEY(package_id) REFERENCES tender_packages(id),
                    FOREIGN KEY(run_id) REFERENCES run_records(id),
                    CONSTRAINT uq_checklist_slot UNIQUE (package_id, run_id, item_key)
                );
                INSERT INTO tender_packages VALUES (
                    'pkg1', 'Preserved Tender', 'BID-1', 'en', 'draft', NULL,
                    '2026-12-01T00:00:00+00:00', '2026-12-01T00:00:00+00:00'
                );
        """)
        raw_conn.close()

        try:
            status = db_mod.bootstrap_database()
            assert status == "adopted_and_upgraded"
            backups = list(tmp_path.glob("legacy_unversioned.db.bak-*"))
            assert len(backups) == 1

            with db_mod.session_scope() as session:
                pkg = PackageRepo.get(session, "pkg1")
                assert pkg is not None
                assert pkg.title == "Preserved Tender"
        finally:
            db_mod.reset_engine()

    def test_unknown_existing_schema_refuses_without_data_loss(self, tmp_path, monkeypatch):
        db_path = tmp_path / "foreign.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE unrelated_app_data (id INTEGER PRIMARY KEY, secret TEXT)")
        conn.execute("INSERT INTO unrelated_app_data VALUES (1, 'keep-me')")
        conn.commit()
        conn.close()

        monkeypatch.setenv("TENDERAUDIT_DB", str(db_path))
        db_mod.reset_engine()
        try:
            with pytest.raises(db_mod.DatabaseMigrationError, match="unknown or incompatible schema"):
                db_mod.bootstrap_database()

            # Verify existing data was untouched
            conn2 = sqlite3.connect(str(db_path))
            row = conn2.execute("SELECT secret FROM unrelated_app_data WHERE id = 1").fetchone()
            conn2.close()
            assert row == ("keep-me",)
        finally:
            db_mod.reset_engine()


# ---------------------------------------------------------------------------
# Workstreams 2 & 3 — Manifest immutability, claims, recovery, cancellation
# ---------------------------------------------------------------------------

class TestWorkerDurabilityAndLifecycle:

    def test_two_simultaneous_claims_award_exactly_one_winner(self, tmp_path, monkeypatch):
        _setup_isolated_env(tmp_path, monkeypatch)
        db_mod.bootstrap_database()
        try:
            with db_mod.session_scope() as session:
                pkg = PackageRepo.create(session, title="Race")
                session.flush()
                run = RunRepo.create(session, package_id=pkg.id, mode="quick")
                session.commit()
                run_id = run.id

            with db_mod.session_scope() as s1, db_mod.session_scope() as s2:
                c1 = RunRepo.claim_next(s1, attempt_token="tok-1")
                s1.commit()
                c2 = RunRepo.claim_next(s2, attempt_token="tok-2")
                s2.commit()
                assert c1 is not None and c1.id == run_id
                assert c2 is None
        finally:
            db_mod.reset_engine()

    def test_expired_lease_recovers_and_stale_owner_cannot_publish(self, tmp_path, monkeypatch):
        _setup_isolated_env(tmp_path, monkeypatch)
        db_mod.bootstrap_database()
        try:
            t0 = datetime(2026, 12, 15, 10, 0, 0, tzinfo=timezone.utc)
            with db_mod.session_scope() as session:
                pkg = PackageRepo.create(session, title="Lease test")
                session.flush()
                run = RunRepo.create(session, package_id=pkg.id, mode="quick")
                session.commit()
                run_id = run.id

            with db_mod.session_scope() as session:
                claimed = RunRepo.claim_next(session, attempt_token="old-tok", lease_seconds=60, now=t0)
                session.commit()
                assert claimed is not None

            # Active heartbeat at t0 + 40s: NOT expired at t0 + 90s
            with db_mod.session_scope() as session:
                assert RunRepo.heartbeat(session, run_id, attempt_token="old-tok", lease_seconds=60, now=t0 + timedelta(seconds=40))
                session.commit()
            with db_mod.session_scope() as session:
                assert RunRepo.reclaim_stale(session, lease_seconds=60, max_attempts=3, now=t0 + timedelta(seconds=90)) == []

            # At t0 + 120s (80s since last heartbeat > 60s lease): reclaimed back to queued
            with db_mod.session_scope() as session:
                reclaimed = RunRepo.reclaim_stale(session, lease_seconds=60, max_attempts=3, now=t0 + timedelta(seconds=120))
                session.commit()
                assert len(reclaimed) == 1
                assert reclaimed[0].status == "queued"

            # Old owner cannot complete or fail
            with db_mod.session_scope() as session:
                assert RunRepo.complete(session, run_id, "fake.json", attempt_token="old-tok") is False
                assert RunRepo.fail(session, run_id, "late fail", attempt_token="old-tok") is False
        finally:
            db_mod.reset_engine()

    def test_manifest_mutation_after_enqueue_does_not_alter_snapshot(self, tmp_path, monkeypatch):
        _setup_isolated_env(tmp_path, monkeypatch)
        pdf1 = _make_text_pdf(tmp_path / "p1.pdf", ["Bid Number : GEM/2026/B/1111111"])
        pdf2 = _make_text_pdf(tmp_path / "p2.pdf", ["Local office or branch in Dehradun."])

        # Pause worker before enqueueing so we can mutate membership before claim
        with TestClient(main_mod.app) as client:
            tenders_mod.stop_worker()
            pkg_id = client.post("/tenders", json={"title": "Manifest Lock"}).json()["id"]
            d1 = client.post(f"/tenders/{pkg_id}/documents", files={"file": ("p1.pdf", pdf1.read_bytes(), "application/pdf")}).json()["document_id"]
            run_id = client.post(f"/tenders/{pkg_id}/runs", json={"mode": "quick"}).json()["run_id"]

            # Exclude d1 and add p2 AFTER enqueue
            client.patch(f"/tenders/{pkg_id}/documents/{d1}", json={"included": False})
            client.post(f"/tenders/{pkg_id}/documents", files={"file": ("p2.pdf", pdf2.read_bytes(), "application/pdf")})

            # Now restart worker; run must still process p1 (not p2)
            tenders_mod.start_worker()
            tenders_mod._wake_worker()
            res = _poll_until_terminal(client, pkg_id, run_id)
            assert res["status"] == "done"
            report = client.get(f"/tenders/{pkg_id}/runs/{run_id}/report").json()
            assert [d["display_name"] for d in report["coverage"]["documents"]] == ["p1.pdf"]

    def test_restart_resumes_queued_work_and_preserves_idempotency(self, tmp_path, monkeypatch):
        _setup_isolated_env(tmp_path, monkeypatch)
        pdf1 = _make_text_pdf(tmp_path / "p1.pdf", ["Bid Number : GEM/2026/B/2222222"])

        with TestClient(main_mod.app) as client:
            tenders_mod.stop_worker()
            pkg_id = client.post("/tenders", json={"title": "Restart Resume"}).json()["id"]
            client.post(f"/tenders/{pkg_id}/documents", files={"file": ("p1.pdf", pdf1.read_bytes(), "application/pdf")})
            r1 = client.post(f"/tenders/{pkg_id}/runs", json={"mode": "quick", "idempotency_key": "req-abc"})
            r2 = client.post(f"/tenders/{pkg_id}/runs", json={"mode": "quick", "idempotency_key": "req-abc"})
            assert r1.json()["run_id"] == r2.json()["run_id"]
            run_id = r1.json()["run_id"]

        # Simulate process restart: new TestClient starts worker and picks up queued DB row
        with TestClient(main_mod.app) as client2:
            res = _poll_until_terminal(client2, pkg_id, run_id)
            assert res["status"] == "done"
            report = client2.get(f"/tenders/{pkg_id}/runs/{run_id}/report").json()
            assert report["metadata"]["tender_id"] == "GEM/2026/B/2222222"

    def test_cancellation_and_worker_survival_and_latest_run_protection(self, tmp_path, monkeypatch):
        _setup_isolated_env(tmp_path, monkeypatch)
        pdf1 = _make_text_pdf(tmp_path / "good.pdf", ["Bid Number : GEM/2026/B/3333333"])
        empty_pdf = _make_text_pdf(tmp_path / "empty.pdf", ["Nothing relevant here."])

        with TestClient(main_mod.app) as client:
            pkg_id = client.post("/tenders", json={"title": "Survival"}).json()["id"]
            d_good = client.post(f"/tenders/{pkg_id}/documents", files={"file": ("good.pdf", pdf1.read_bytes(), "application/pdf")}).json()["document_id"]

            # 1. Successful run
            run_ok = client.post(f"/tenders/{pkg_id}/runs", json={"mode": "quick"}).json()["run_id"]
            assert _poll_until_terminal(client, pkg_id, run_ok)["status"] == "done"

            # 2. Cancelled-before-start run must not publish or overwrite latest_run_id
            tenders_mod.stop_worker()
            run_cancel = client.post(f"/tenders/{pkg_id}/runs", json={"mode": "quick"}).json()["run_id"]
            c_resp = client.post(f"/tenders/{pkg_id}/runs/{run_cancel}/cancel")
            assert c_resp.status_code == 200
            tenders_mod.start_worker()
            assert client.get(f"/tenders/{pkg_id}/runs/{run_cancel}").json()["status"] == "cancelled"
            assert client.get(f"/tenders/{pkg_id}").json()["latest_run_id"] == run_ok

            # 3. Deliberately failed run (stored file missing on disk) followed by another successful run
            missing_pdf = _make_text_pdf(tmp_path / "missing.pdf", ["Bid Number : GEM/2026/B/3333333", "Terms annexure"])
            d_miss = client.post(f"/tenders/{pkg_id}/documents", files={"file": ("missing.pdf", missing_pdf.read_bytes(), "application/pdf")}).json()["document_id"]
            client.patch(f"/tenders/{pkg_id}/documents/{d_good}", json={"included": False})
            for p in tenders_mod.UPLOAD_DIR.glob("*.pdf"):
                if p.read_bytes() == missing_pdf.read_bytes():
                    p.unlink()
            run_fail = client.post(f"/tenders/{pkg_id}/runs", json={"mode": "quick"}).json()["run_id"]
            assert _poll_until_terminal(client, pkg_id, run_fail)["status"] == "failed"
            assert client.get(f"/tenders/{pkg_id}").json()["latest_run_id"] == run_ok

            # Worker survived and processes next valid run
            client.patch(f"/tenders/{pkg_id}/documents/{d_miss}", json={"included": False})
            client.patch(f"/tenders/{pkg_id}/documents/{d_good}", json={"included": True})
            run_ok2 = client.post(f"/tenders/{pkg_id}/runs", json={"mode": "quick"}).json()["run_id"]
            assert _poll_until_terminal(client, pkg_id, run_ok2)["status"] == "done"

    def test_partial_coverage_with_unsupported_member(self, tmp_path, monkeypatch):
        _setup_isolated_env(tmp_path, monkeypatch)
        pdf1 = _make_text_pdf(tmp_path / "good.pdf", ["Bid Number : GEM/2026/B/4444444"])
        # Empty-evidence PDF triggers partial coverage in Phase 4.2
        empty_pdf = _make_text_pdf(tmp_path / "notes.pdf", ["General memo without tender fields."])

        with TestClient(main_mod.app) as client:
            pkg_id = client.post("/tenders", json={"title": "Partial"}).json()["id"]
            client.post(f"/tenders/{pkg_id}/documents", files={"file": ("good.pdf", pdf1.read_bytes(), "application/pdf")})
            client.post(f"/tenders/{pkg_id}/documents", files={"file": ("notes.pdf", empty_pdf.read_bytes(), "application/pdf")})
            run_id = client.post(f"/tenders/{pkg_id}/runs", json={"mode": "quick"}).json()["run_id"]
            assert _poll_until_terminal(client, pkg_id, run_id)["status"] == "done"

            report = client.get(f"/tenders/{pkg_id}/runs/{run_id}/report").json()
            assert report["coverage"]["status"] == "partial"
            assert report["coverage"]["decision_allowed"] is False
            assert report["coverage"]["empty_evidence_count"] == 1


# ---------------------------------------------------------------------------
# Real-document two-PDF integration + restart recovery
# ---------------------------------------------------------------------------

def test_real_demo_two_pdf_package_and_restart_recovery(tmp_path, monkeypatch):
    """Mandatory real-world verification using GeM-Bidding-10262878.pdf and 78.pdf."""
    demo_main = Path("frontend/public/demo/GeM-Bidding-10262878.pdf")
    demo_terms = Path("frontend/public/demo/78.pdf")
    assert demo_main.is_file() and demo_terms.is_file()

    monkeypatch.setenv("OCR_BACKEND", "tesseract")
    _setup_isolated_env(tmp_path, monkeypatch)

    with TestClient(main_mod.app) as client:
        pkg = client.post("/tenders", json={"title": "GeM Staff Car", "language": "hi"})
        assert pkg.status_code == 201
        pkg_id = pkg.json()["id"]

        r1 = client.post(
            f"/tenders/{pkg_id}/documents",
            files={"file": ("GeM-Bidding-10262878.pdf", demo_main.read_bytes(), "application/pdf")},
        )
        r2 = client.post(
            f"/tenders/{pkg_id}/documents",
            files={"file": ("78.pdf", demo_terms.read_bytes(), "application/pdf")},
        )
        assert r1.status_code == 202 and r2.status_code == 202
        doc1_id = r1.json()["document_id"]
        doc2_id = r2.json()["document_id"]

        manifest = client.get(f"/tenders/{pkg_id}/documents").json()
        assert len(manifest) == 2

        run_resp = client.post(f"/tenders/{pkg_id}/runs", json={"mode": "quick", "language": "hi"})
        assert run_resp.status_code == 202
        run_id = run_resp.json()["run_id"]

        term = _poll_until_terminal(client, pkg_id, run_id, timeout=30.0)
        assert term["status"] == "done", f"Real PDF run failed: {term}"

        rep_en = client.get(f"/tenders/{pkg_id}/runs/{run_id}/report?language=en").json()
        rep_hi = client.get(f"/tenders/{pkg_id}/runs/{run_id}/report?language=hi").json()

        # Verify evidence from BOTH documents
        ev_by_doc = {doc1_id: [], doc2_id: []}
        for ev in rep_en["evidence"]:
            ev_by_doc.setdefault(ev["document_id"], []).append(ev)
        assert len(ev_by_doc[doc1_id]) > 0
        assert len(ev_by_doc[doc2_id]) > 0

        # Main bid facts
        assert rep_en["metadata"]["tender_id"] == "GEM/2026/B/8357933"
        assert rep_en["eligibility_criteria"]["min_avg_annual_turnover"] == 2000000
        assert rep_en["metadata"]["submission_deadline"] is not None

        # Scanned terms facts (Dehradun office + UK 07 registration)
        terms_fields = {e["field"]: e["value"] for e in ev_by_doc[doc2_id]}
        assert "Dehradun" in str(terms_fields.get("local_office", ""))
        assert "UK 07" in str(terms_fields.get("vehicle_registration", ""))

        # Evidence endpoint verification for both documents
        ev1_id = ev_by_doc[doc1_id][0]["evidence_id"]
        ev2_id = ev_by_doc[doc2_id][0]["evidence_id"]
        assert client.get(f"/tenders/{pkg_id}/runs/{run_id}/evidence/{ev1_id}").status_code == 200
        assert client.get(f"/tenders/{pkg_id}/runs/{run_id}/evidence/{ev2_id}").status_code == 200

        # Financial precision invariant across EN and HI
        assert rep_en["eligibility_criteria"] == rep_hi["eligibility_criteria"]
        assert rep_en["emd_and_exemptions"] == rep_hi["emd_and_exemptions"]
        assert format_inr_gap(Decimal("2000000")) == "₹20,00,000"
        assert "₹5,00,000.50" in render_gap_message("gap.turnover_below", Decimal("500000.50"), "en")
        assert "₹5,00,000.50" in render_gap_message("gap.turnover_below", Decimal("500000.50"), "hi")

    # Simulate full backend restart and retrieve the identical historical report
    db_mod.reset_engine()
    with TestClient(main_mod.app) as client_restarted:
        hist_en = client_restarted.get(f"/tenders/{pkg_id}/runs/{run_id}/report?language=en")
        assert hist_en.status_code == 200
        assert hist_en.json() == rep_en
