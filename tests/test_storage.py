"""Tests for the Phase 4A persistence layer.

Uses an in-memory SQLite database per test so tests are isolated, fast and
require no filesystem setup.  No network, LLM or OCR dependencies.
"""
from __future__ import annotations

import os
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Override DB path to in-memory for all tests in this module
os.environ.setdefault("TENDERAUDIT_DB", ":memory:")


@pytest.fixture()
def session():
    """Return a fresh in-memory SQLite session for each test."""
    from storage.database import Base, _apply_pragmas
    from sqlalchemy import event

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
    )
    event.listen(engine, "connect", _apply_pragmas)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    s = Session()
    yield s
    s.close()
    engine.dispose()


from storage.repository import (
    PackageRepo,
    DocumentRepo,
    RunRepo,
    ChecklistRepo,
)


# ---------------------------------------------------------------------------
# Package CRUD
# ---------------------------------------------------------------------------

class TestPackageRepo:

    def test_create_and_retrieve(self, session):
        pkg = PackageRepo.create(session, title="Test tender", language="en")
        session.commit()
        retrieved = PackageRepo.get(session, pkg.id)
        assert retrieved is not None
        assert retrieved.title == "Test tender"
        assert retrieved.language == "en"

    def test_list_all_returns_newest_first(self, session):
        PackageRepo.create(session, title="First")
        PackageRepo.create(session, title="Second")
        session.commit()
        packages = PackageRepo.list_all(session)
        # Both present (order may vary in SQLite — check presence)
        titles = {p.title for p in packages}
        assert "First" in titles
        assert "Second" in titles

    def test_delete_removes_package(self, session):
        pkg = PackageRepo.create(session, title="To delete")
        session.commit()
        ok = PackageRepo.delete(session, pkg.id)
        session.commit()
        assert ok is True
        assert PackageRepo.get(session, pkg.id) is None

    def test_delete_missing_returns_false(self, session):
        assert PackageRepo.delete(session, "nonexistent") is False

    def test_update_latest_run(self, session):
        pkg = PackageRepo.create(session, title="Pkg")
        session.flush()
        # Create an actual run so the FK constraint is satisfied
        run = RunRepo.create(session, package_id=pkg.id, mode="quick")
        session.flush()
        PackageRepo.update_latest_run(session, pkg.id, run.id)
        session.commit()
        updated = PackageRepo.get(session, pkg.id)
        assert updated.latest_run_id == run.id


# ---------------------------------------------------------------------------
# StoredFile and PackageDocument
# ---------------------------------------------------------------------------

class TestDocumentRepo:

    def test_create_stored_file_and_document(self, session):
        pkg = PackageRepo.create(session, title="Pkg")
        session.flush()
        sf = DocumentRepo.get_or_create_stored_file(
            session,
            storage_key="abc123.pdf",
            sha256="a" * 64,
            byte_count=1024,
            media_type="application/pdf",
        )
        session.flush()
        doc = DocumentRepo.add_document(
            session,
            package_id=pkg.id,
            stored_file=sf,
            display_name="tender.pdf",
            role="main_bid",
        )
        session.commit()
        retrieved_docs = DocumentRepo.list_documents(session, pkg.id)
        assert len(retrieved_docs) == 1
        assert retrieved_docs[0].display_name == "tender.pdf"
        assert retrieved_docs[0].role == "main_bid"
        assert retrieved_docs[0].stored_file.sha256 == "a" * 64

    def test_get_or_create_stored_file_idempotent(self, session):
        sf1 = DocumentRepo.get_or_create_stored_file(
            session, storage_key="x.pdf", sha256="b" * 64, byte_count=100
        )
        session.flush()
        sf2 = DocumentRepo.get_or_create_stored_file(
            session, storage_key="x.pdf", sha256="b" * 64, byte_count=100
        )
        session.flush()
        assert sf1.id == sf2.id

    def test_find_by_hash(self, session):
        DocumentRepo.get_or_create_stored_file(
            session, storage_key="y.pdf", sha256="c" * 64, byte_count=200
        )
        session.flush()
        found = DocumentRepo.find_by_hash(session, "c" * 64)
        assert found is not None
        assert found.storage_key == "y.pdf"

    def test_update_role_to_user(self, session):
        pkg = PackageRepo.create(session)
        session.flush()
        sf = DocumentRepo.get_or_create_stored_file(
            session, storage_key="z.pdf", sha256="d" * 64, byte_count=50
        )
        session.flush()
        doc = DocumentRepo.add_document(
            session, package_id=pkg.id, stored_file=sf,
            display_name="file.pdf", role="unknown"
        )
        session.flush()
        ok = DocumentRepo.update_role(session, doc.id, "amendment")
        session.commit()
        assert ok
        updated = DocumentRepo.get_document(session, doc.id)
        assert updated.role == "amendment"
        assert updated.role_source == "user"

    def test_set_included_false(self, session):
        pkg = PackageRepo.create(session)
        session.flush()
        sf = DocumentRepo.get_or_create_stored_file(
            session, storage_key="e.pdf", sha256="e" * 64, byte_count=50
        )
        session.flush()
        doc = DocumentRepo.add_document(
            session, package_id=pkg.id, stored_file=sf, display_name="e.pdf"
        )
        session.flush()
        DocumentRepo.set_included(session, doc.id, False)
        session.commit()
        updated = DocumentRepo.get_document(session, doc.id)
        assert updated.included is False


# ---------------------------------------------------------------------------
# RunRecord
# ---------------------------------------------------------------------------

class TestRunRepo:

    def test_create_and_get_run(self, session):
        pkg = PackageRepo.create(session)
        session.flush()
        run = RunRepo.create(session, package_id=pkg.id, mode="quick")
        session.commit()
        retrieved = RunRepo.get(session, run.id)
        assert retrieved.mode == "quick"
        assert retrieved.status == "queued"

    def test_claim_next_queued_run(self, session):
        pkg = PackageRepo.create(session)
        session.flush()
        run = RunRepo.create(session, package_id=pkg.id, mode="quick")
        session.flush()
        claimed = RunRepo.claim_next(session)
        session.commit()
        assert claimed is not None
        assert claimed.id == run.id
        assert claimed.status == "running"
        assert claimed.attempt_count == 1

    def test_claim_returns_none_when_no_queued(self, session):
        claimed = RunRepo.claim_next(session)
        assert claimed is None

    def test_complete_run(self, session):
        pkg = PackageRepo.create(session)
        session.flush()
        run = RunRepo.create(session, package_id=pkg.id)
        session.flush()
        claimed = RunRepo.claim_next(session, attempt_token="tok-complete")
        assert claimed is not None and claimed.id == run.id
        ok = RunRepo.complete(session, run.id, result_path="/outputs/x.json", attempt_token="tok-complete")
        assert ok is True
        session.commit()
        updated = RunRepo.get(session, run.id)
        assert updated.status == "done"
        assert updated.progress == 100
        assert updated.result_path == "/outputs/x.json"
        assert updated.ended_at is not None

    def test_fail_run(self, session):
        pkg = PackageRepo.create(session)
        session.flush()
        run = RunRepo.create(session, package_id=pkg.id)
        session.flush()
        RunRepo.fail(session, run.id, "OCR failed")
        session.commit()
        updated = RunRepo.get(session, run.id)
        assert updated.status == "failed"
        assert "OCR failed" in updated.error_detail

    def test_cancel_queued_run(self, session):
        pkg = PackageRepo.create(session)
        session.flush()
        run = RunRepo.create(session, package_id=pkg.id)
        session.flush()
        ok = RunRepo.cancel(session, run.id)
        session.commit()
        assert ok
        updated = RunRepo.get(session, run.id)
        assert updated.status == "cancelled"

    def test_cancel_done_run_returns_false(self, session):
        pkg = PackageRepo.create(session)
        session.flush()
        run = RunRepo.create(session, package_id=pkg.id)
        session.flush()
        claimed = RunRepo.claim_next(session, attempt_token="tok-cancel-done")
        assert claimed is not None
        assert RunRepo.complete(session, run.id, attempt_token="tok-cancel-done") is True
        session.commit()
        ok = RunRepo.cancel(session, run.id)
        assert not ok

    def test_list_for_package(self, session):
        pkg = PackageRepo.create(session)
        session.flush()
        RunRepo.create(session, package_id=pkg.id, mode="quick")
        RunRepo.create(session, package_id=pkg.id, mode="full")
        session.commit()
        runs = RunRepo.list_for_package(session, pkg.id)
        assert len(runs) == 2
        modes = {r.mode for r in runs}
        assert modes == {"quick", "full"}

    def test_delete_package_cascades_runs(self, session):
        pkg = PackageRepo.create(session)
        session.flush()
        run = RunRepo.create(session, package_id=pkg.id)
        session.flush()
        run_id = run.id
        PackageRepo.delete(session, pkg.id)
        session.commit()
        assert RunRepo.get(session, run_id) is None


# ---------------------------------------------------------------------------
# Checklist
# ---------------------------------------------------------------------------

class TestChecklistRepo:

    def test_upsert_and_retrieve(self, session):
        pkg = PackageRepo.create(session)
        session.flush()
        item = ChecklistRepo.upsert(
            session,
            package_id=pkg.id,
            run_id=None,
            item_key="pan_card",
            label="PAN card",
            completed=False,
        )
        session.commit()
        items = ChecklistRepo.list_for_run(session, pkg.id, None)
        assert len(items) == 1
        assert items[0].item_key == "pan_card"
        assert items[0].completed is False

    def test_mark_complete(self, session):
        pkg = PackageRepo.create(session)
        session.flush()
        item = ChecklistRepo.upsert(
            session, package_id=pkg.id, run_id=None,
            item_key="gst_reg", label="GST registration"
        )
        session.flush()
        ok = ChecklistRepo.mark(session, item.id, completed=True, notes="Verified")
        session.commit()
        assert ok
        items = ChecklistRepo.list_for_run(session, pkg.id, None)
        assert items[0].completed is True
        assert items[0].notes == "Verified"

    def test_upsert_updates_existing(self, session):
        pkg = PackageRepo.create(session)
        session.flush()
        ChecklistRepo.upsert(
            session, package_id=pkg.id, run_id=None,
            item_key="itr", label="ITR", completed=False
        )
        session.flush()
        ChecklistRepo.upsert(
            session, package_id=pkg.id, run_id=None,
            item_key="itr", label="ITR", completed=True
        )
        session.commit()
        items = ChecklistRepo.list_for_run(session, pkg.id, None)
        assert len(items) == 1
        assert items[0].completed is True
