"""Repository helpers — thin wrappers around SQLAlchemy sessions.

Each function takes a Session as its first argument so callers control
transaction boundaries.  No function opens or commits a transaction on its
own; the caller decides when to commit.

This keeps the repositories simple and testable with an in-memory SQLite
database, and ensures that callers never accidentally hold a write transaction
across OCR or inference.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import select, update
from sqlalchemy.orm import Session, joinedload

from .models import (
    ChecklistItem,
    PackageDocument,
    ReviewEvent,
    RunRecord,
    StoredFile,
    TenderPackage,
    _now_utc,
)


# ---------------------------------------------------------------------------
# Package
# ---------------------------------------------------------------------------

class PackageRepo:

    @staticmethod
    def create(session: Session, *, title: Optional[str] = None,
               bid_reference: Optional[str] = None, language: str = "en",
               default_mode: str = "quick") -> TenderPackage:
        pkg = TenderPackage(
            title=title,
            bid_reference=bid_reference,
            language=language,
            default_mode=default_mode,
        )
        session.add(pkg)
        return pkg

    @staticmethod
    def append_archive_outcomes(session: Session, package_id: str, new_outcomes: list[dict]) -> None:
        pkg = session.get(TenderPackage, package_id)
        if pkg is None or not new_outcomes:
            return
        existing = json.loads(pkg.archive_outcomes) if pkg.archive_outcomes else []
        existing.extend(new_outcomes)
        pkg.archive_outcomes = json.dumps(existing, ensure_ascii=False)
        pkg.updated_at = _now_utc()

    @staticmethod
    def get(session: Session, package_id: str) -> Optional[TenderPackage]:
        return session.get(TenderPackage, package_id)

    @staticmethod
    def list_all(session: Session) -> list[TenderPackage]:
        return list(session.scalars(
            select(TenderPackage).order_by(TenderPackage.created_at.desc())
        ))

    @staticmethod
    def update_latest_run(session: Session, package_id: str, run_id: str) -> bool:
        """Advance ``latest_run_id`` only if ``run_id`` is newer than the current latest run."""
        pkg = session.get(TenderPackage, package_id)
        new_run = session.get(RunRecord, run_id)
        if pkg is None or new_run is None:
            return False

        if pkg.latest_run_id is not None and pkg.latest_run_id != run_id:
            cur_run = session.get(RunRecord, pkg.latest_run_id)
            if cur_run is not None:
                if (new_run.created_at, new_run.id) < (cur_run.created_at, cur_run.id):
                    return False

        stmt = update(TenderPackage).where(TenderPackage.id == package_id)
        if pkg.latest_run_id is None:
            stmt = stmt.where(TenderPackage.latest_run_id.is_(None))
        else:
            stmt = stmt.where(TenderPackage.latest_run_id == pkg.latest_run_id)
        res = session.execute(stmt.values(latest_run_id=run_id, updated_at=_now_utc()))
        return res.rowcount == 1

    @staticmethod
    def delete(session: Session, package_id: str) -> bool:
        pkg = session.get(TenderPackage, package_id)
        if pkg is None:
            return False
        from sqlalchemy import delete as sa_delete
        session.execute(sa_delete(ReviewEvent).where(ReviewEvent.package_id == package_id))
        session.delete(pkg)
        return True


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------

class DocumentRepo:

    @staticmethod
    def get_or_create_stored_file(
        session: Session,
        *,
        storage_key: str,
        sha256: str,
        byte_count: int,
        media_type: Optional[str] = None,
    ) -> StoredFile:
        existing = session.scalar(
            select(StoredFile).where(StoredFile.storage_key == storage_key)
        )
        if existing:
            return existing
        sf = StoredFile(
            storage_key=storage_key,
            sha256=sha256,
            byte_count=byte_count,
            media_type=media_type,
        )
        session.add(sf)
        return sf

    @staticmethod
    def find_by_hash(session: Session, sha256: str) -> Optional[StoredFile]:
        return session.scalar(
            select(StoredFile).where(StoredFile.sha256 == sha256)
        )

    @staticmethod
    def add_document(
        session: Session,
        *,
        package_id: str,
        stored_file: StoredFile,
        display_name: str,
        role: str = "unknown",
        role_source: str = "auto",
        relative_path: Optional[str] = None,
        archive_lineage: Optional[list[str]] = None,
    ) -> PackageDocument:
        doc = PackageDocument(
            package_id=package_id,
            stored_file_id=stored_file.id,
            display_name=display_name,
            role=role,
            role_source=role_source,
            relative_path=relative_path,
            archive_lineage=json.dumps(archive_lineage) if archive_lineage else None,
        )
        session.add(doc)
        return doc

    @staticmethod
    def list_documents(session: Session, package_id: str) -> list[PackageDocument]:
        return list(session.scalars(
            select(PackageDocument)
            .options(joinedload(PackageDocument.stored_file))
            .where(PackageDocument.package_id == package_id)
            .order_by(PackageDocument.created_at, PackageDocument.id)
        ))

    @staticmethod
    def get_document(session: Session, doc_id: str) -> Optional[PackageDocument]:
        return session.get(PackageDocument, doc_id)

    @staticmethod
    def update_role(session: Session, doc_id: str, role: str) -> bool:
        doc = session.get(PackageDocument, doc_id)
        if doc is None:
            return False
        doc.role = role
        doc.role_source = "user"
        doc.updated_at = _now_utc()
        return True

    @staticmethod
    def set_included(session: Session, doc_id: str, included: bool) -> bool:
        doc = session.get(PackageDocument, doc_id)
        if doc is None:
            return False
        doc.included = included
        doc.updated_at = _now_utc()
        return True


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

class RunRepo:

    @staticmethod
    def _iso(dt: Optional[datetime] = None) -> str:
        val = dt or datetime.now(timezone.utc)
        if val.tzinfo is None:
            val = val.replace(tzinfo=timezone.utc)
        return val.astimezone(timezone.utc).isoformat(timespec="seconds")

    @staticmethod
    def _parse_utc(raw: Optional[str]) -> Optional[datetime]:
        if not raw:
            return None
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except (ValueError, TypeError):
            return None

    @staticmethod
    def create(
        session: Session,
        *,
        package_id: str,
        mode: str = "quick",
        input_manifest: Optional[dict] = None,
        manifest_fingerprint: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        language: str = "en",
        parent_run_id: Optional[str] = None,
        revision_number: int = 1,
        as_of_date: Optional[str] = None,
    ) -> RunRecord:
        run = RunRecord(
            package_id=package_id,
            mode=mode,
            input_manifest=json.dumps(input_manifest, sort_keys=True) if input_manifest else None,
            manifest_fingerprint=manifest_fingerprint,
            idempotency_key=idempotency_key,
            language=language,
            parent_run_id=parent_run_id,
            revision_number=revision_number,
            as_of_date=as_of_date,
        )
        session.add(run)
        return run

    @staticmethod
    def get(session: Session, run_id: str) -> Optional[RunRecord]:
        return session.get(RunRecord, run_id)

    @staticmethod
    def get_by_idempotency_key(
        session: Session, package_id: str, idempotency_key: str
    ) -> Optional[RunRecord]:
        return session.scalar(
            select(RunRecord).where(
                RunRecord.package_id == package_id,
                RunRecord.idempotency_key == idempotency_key,
            )
        )

    @staticmethod
    def list_for_package(session: Session, package_id: str) -> list[RunRecord]:
        return list(session.scalars(
            select(RunRecord)
            .where(RunRecord.package_id == package_id)
            .order_by(RunRecord.created_at.desc())
        ))

    @staticmethod
    def claim_next(
        session: Session,
        *,
        attempt_token: Optional[str] = None,
        lease_seconds: int = 120,
        now: Optional[datetime] = None,
    ) -> Optional[RunRecord]:
        """Atomically claim the oldest queued run via a guarded UPDATE.

        Two concurrent sessions cannot claim the same run: only the session
        whose ``UPDATE ... WHERE id = :id AND status = 'queued'`` affects
        1 row wins ownership.
        """
        import uuid

        token = attempt_token or uuid.uuid4().hex
        now_dt = now or datetime.now(timezone.utc)
        now_iso = RunRepo._iso(now_dt)
        lease_iso = RunRepo._iso(now_dt + timedelta(seconds=lease_seconds))

        # Loop in case a concurrent worker claimed the top candidate between SELECT and UPDATE.
        for _ in range(5):
            candidate_id = session.scalar(
                select(RunRecord.id)
                .where(RunRecord.status == "queued")
                .order_by(RunRecord.created_at.asc(), RunRecord.id.asc())
                .limit(1)
            )
            if candidate_id is None:
                return None

            res = session.execute(
                update(RunRecord)
                .where(
                    RunRecord.id == candidate_id,
                    RunRecord.status == "queued",
                )
                .values(
                    status="running",
                    attempt_count=RunRecord.attempt_count + 1,
                    attempt_token=token,
                    started_at=now_iso,
                    heartbeat_at=now_iso,
                    lease_expires_at=lease_iso,
                )
            )
            if res.rowcount == 1:
                session.flush()
                run = session.get(RunRecord, candidate_id)
                if run is not None:
                    session.refresh(run)
                return run
        return None

    @staticmethod
    def reclaim_stale(
        session: Session,
        lease_seconds: int = 120,
        *,
        max_attempts: int = 3,
        now: Optional[datetime] = None,
    ) -> list[RunRecord]:
        """Recover running runs whose lease/heartbeat has expired.

        - If ``attempt_count < max_attempts``: transition ``running -> queued``
          so the worker can retry.
        - If ``attempt_count >= max_attempts``: transition ``running -> failed``
          with ``error_code='LEASE_EXPIRED_MAX_ATTEMPTS'`` so a poison run does
          not loop forever.
        """
        now_dt = now or datetime.now(timezone.utc)
        now_iso = RunRepo._iso(now_dt)
        cutoff = now_dt - timedelta(seconds=lease_seconds)

        stale = list(session.scalars(
            select(RunRecord).where(
                RunRecord.status == "running",
                RunRecord.heartbeat_at.is_not(None),
            )
        ))
        recovered: list[RunRecord] = []
        for run in stale:
            hb_dt = RunRepo._parse_utc(run.heartbeat_at)
            if hb_dt is None or hb_dt >= cutoff:
                continue

            if run.attempt_count >= max_attempts:
                res = session.execute(
                    update(RunRecord)
                    .where(
                        RunRecord.id == run.id,
                        RunRecord.status == "running",
                        RunRecord.attempt_token == run.attempt_token,
                    )
                    .values(
                        status="failed",
                        attempt_token=None,
                        error_code="LEASE_EXPIRED_MAX_ATTEMPTS",
                        error_detail=(
                            f"Run lease expired after {run.attempt_count} attempt(s); "
                            "retry budget exhausted."
                        ),
                        ended_at=now_iso,
                    )
                )
            else:
                res = session.execute(
                    update(RunRecord)
                    .where(
                        RunRecord.id == run.id,
                        RunRecord.status == "running",
                        RunRecord.attempt_token == run.attempt_token,
                    )
                    .values(
                        status="queued",
                        attempt_token=None,
                        heartbeat_at=None,
                        lease_expires_at=None,
                        progress_message="Requeued after worker lease expiration",
                    )
                )
            if res.rowcount == 1:
                session.flush()
                session.refresh(run)
                recovered.append(run)
        return recovered

    @staticmethod
    def heartbeat(
        session: Session,
        run_id: str,
        *,
        attempt_token: Optional[str] = None,
        lease_seconds: int = 120,
        now: Optional[datetime] = None,
    ) -> bool:
        now_dt = now or datetime.now(timezone.utc)
        now_iso = RunRepo._iso(now_dt)
        lease_iso = RunRepo._iso(now_dt + timedelta(seconds=lease_seconds))
        stmt = (
            update(RunRecord)
            .where(RunRecord.id == run_id, RunRecord.status == "running")
        )
        if attempt_token is not None:
            stmt = stmt.where(RunRecord.attempt_token == attempt_token)
        res = session.execute(stmt.values(heartbeat_at=now_iso, lease_expires_at=lease_iso))
        return res.rowcount == 1

    @staticmethod
    def update_progress(
        session: Session,
        run_id: str,
        progress: int,
        message: Optional[str] = None,
        *,
        attempt_token: Optional[str] = None,
        lease_seconds: int = 120,
        now: Optional[datetime] = None,
    ) -> bool:
        now_dt = now or datetime.now(timezone.utc)
        now_iso = RunRepo._iso(now_dt)
        lease_iso = RunRepo._iso(now_dt + timedelta(seconds=lease_seconds))
        vals: dict = {
            "progress": progress,
            "heartbeat_at": now_iso,
            "lease_expires_at": lease_iso,
        }
        if message is not None:
            vals["progress_message"] = message
        stmt = update(RunRecord).where(RunRecord.id == run_id, RunRecord.status == "running")
        if attempt_token is not None:
            stmt = stmt.where(RunRecord.attempt_token == attempt_token)
        res = session.execute(stmt.values(**vals))
        return res.rowcount == 1

    @staticmethod
    def complete(
        session: Session,
        run_id: str,
        result_path: Optional[str] = None,
        *,
        attempt_token: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> bool:
        now_iso = RunRepo._iso(now)
        stmt = update(RunRecord).where(RunRecord.id == run_id, RunRecord.status == "running")
        if attempt_token is not None:
            stmt = stmt.where(RunRecord.attempt_token == attempt_token)
        res = session.execute(
            stmt.values(
                status="done",
                progress=100,
                result_path=result_path,
                ended_at=now_iso,
                attempt_token=None,
                lease_expires_at=None,
            )
        )
        return res.rowcount == 1

    @staticmethod
    def fail(
        session: Session,
        run_id: str,
        error: str,
        *,
        error_code: Optional[str] = None,
        attempt_token: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> bool:
        now_iso = RunRepo._iso(now)
        if attempt_token is not None:
            stmt = update(RunRecord).where(
                RunRecord.id == run_id,
                RunRecord.status == "running",
                RunRecord.attempt_token == attempt_token,
            )
        else:
            stmt = update(RunRecord).where(
                RunRecord.id == run_id,
                RunRecord.status.in_(("queued", "running")),
            )
        res = session.execute(
            stmt.values(
                status="failed",
                error_code=error_code,
                error_detail=error[:4000],
                ended_at=now_iso,
                attempt_token=None,
                lease_expires_at=None,
            )
        )
        return res.rowcount == 1

    @staticmethod
    def cancel(session: Session, run_id: str, *, now: Optional[datetime] = None) -> bool:
        now_iso = RunRepo._iso(now)
        res = session.execute(
            update(RunRecord)
            .where(
                RunRecord.id == run_id,
                RunRecord.status.in_(("queued", "running")),
            )
            .values(
                status="cancelled",
                ended_at=now_iso,
                attempt_token=None,
                lease_expires_at=None,
            )
        )
        return res.rowcount == 1

    @staticmethod
    def is_owned_running(session: Session, run_id: str, attempt_token: str) -> bool:
        run = session.get(RunRecord, run_id)
        return (
            run is not None
            and run.status == "running"
            and run.attempt_token == attempt_token
        )


# ---------------------------------------------------------------------------
# Review Events (Phase 4.3)
# ---------------------------------------------------------------------------

class ReviewRepo:

    @staticmethod
    def get_by_idempotency_key(
        session: Session, package_id: str, run_id: str, idempotency_key: str
    ) -> Optional[ReviewEvent]:
        return session.scalar(
            select(ReviewEvent).where(
                ReviewEvent.package_id == package_id,
                ReviewEvent.run_id == run_id,
                ReviewEvent.idempotency_key == idempotency_key,
            )
        )

    @staticmethod
    def list_for_run(session: Session, package_id: str, run_id: str) -> list[ReviewEvent]:
        return list(session.scalars(
            select(ReviewEvent)
            .where(ReviewEvent.package_id == package_id, ReviewEvent.run_id == run_id)
            .order_by(ReviewEvent.created_at.asc(), ReviewEvent.id.asc())
        ))

    @staticmethod
    def latest_revision_for_run(session: Session, package_id: str, run_id: str) -> int:
        events = ReviewRepo.list_for_run(session, package_id, run_id)
        if not events:
            return 1
        return max(e.report_revision for e in events)

    @staticmethod
    def create(
        session: Session,
        *,
        package_id: str,
        run_id: str,
        target_key: str,
        action: str,
        selected_candidate_id: Optional[str] = None,
        selected_relation_id: Optional[str] = None,
        prior_interpretation: Optional[dict] = None,
        new_interpretation: Optional[dict] = None,
        rationale: Optional[str] = None,
        actor_label: str = "local_reviewer",
        base_fingerprint: Optional[str] = None,
        report_revision: int = 1,
        idempotency_key: Optional[str] = None,
    ) -> ReviewEvent:
        ev = ReviewEvent(
            package_id=package_id,
            run_id=run_id,
            target_key=target_key,
            action=action,
            selected_candidate_id=selected_candidate_id,
            selected_relation_id=selected_relation_id,
            prior_interpretation=json.dumps(prior_interpretation) if prior_interpretation is not None else None,
            new_interpretation=json.dumps(new_interpretation) if new_interpretation is not None else None,
            rationale=rationale,
            actor_label=actor_label,
            base_fingerprint=base_fingerprint,
            report_revision=report_revision,
            idempotency_key=idempotency_key,
        )
        session.add(ev)
        return ev


# ---------------------------------------------------------------------------
# Checklist
# ---------------------------------------------------------------------------

class ChecklistRepo:

    @staticmethod
    def upsert(
        session: Session,
        *,
        package_id: str,
        run_id: Optional[str],
        item_key: str,
        label: str,
        completed: bool = False,
        notes: Optional[str] = None,
        evidence_ref: Optional[dict] = None,
    ) -> ChecklistItem:
        existing = session.scalar(
            select(ChecklistItem).where(
                ChecklistItem.package_id == package_id,
                ChecklistItem.run_id == run_id,
                ChecklistItem.item_key == item_key,
            )
        )
        if existing:
            existing.completed = completed
            existing.notes = notes
            existing.updated_at = _now_utc()
            if evidence_ref is not None:
                existing.evidence_ref = json.dumps(evidence_ref)
            return existing
        item = ChecklistItem(
            package_id=package_id,
            run_id=run_id,
            item_key=item_key,
            label=label,
            completed=completed,
            notes=notes,
            evidence_ref=json.dumps(evidence_ref) if evidence_ref else None,
        )
        session.add(item)
        return item

    @staticmethod
    def list_for_run(session: Session, package_id: str, run_id: Optional[str]) -> list[ChecklistItem]:
        return list(session.scalars(
            select(ChecklistItem).where(
                ChecklistItem.package_id == package_id,
                ChecklistItem.run_id == run_id,
            ).order_by(ChecklistItem.item_key)
        ))

    @staticmethod
    def mark(
        session: Session,
        item_id: str,
        completed: bool,
        notes: Optional[str] = None,
        *,
        package_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> bool:
        stmt = update(ChecklistItem).where(ChecklistItem.id == item_id)
        if package_id is not None:
            stmt = stmt.where(ChecklistItem.package_id == package_id)
        if run_id is not None:
            stmt = stmt.where(ChecklistItem.run_id == run_id)
        vals: dict = {"completed": completed, "updated_at": _now_utc()}
        if notes is not None:
            vals["notes"] = notes
        res = session.execute(stmt.values(**vals))
        return res.rowcount == 1

    @staticmethod
    def complete(
        session: Session,
        run_id: str,
        result_path: Optional[str] = None,
        *,
        attempt_token: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> bool:
        now_iso = RunRepo._iso(now)
        stmt = update(RunRecord).where(RunRecord.id == run_id, RunRecord.status == "running")
        if attempt_token is not None:
            stmt = stmt.where(RunRecord.attempt_token == attempt_token)
        res = session.execute(
            stmt.values(
                status="done",
                progress=100,
                result_path=result_path,
                ended_at=now_iso,
                attempt_token=None,
                lease_expires_at=None,
            )
        )
        return res.rowcount == 1

    @staticmethod
    def fail(
        session: Session,
        run_id: str,
        error: str,
        *,
        error_code: Optional[str] = None,
        attempt_token: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> bool:
        now_iso = RunRepo._iso(now)
        if attempt_token is not None:
            stmt = update(RunRecord).where(
                RunRecord.id == run_id,
                RunRecord.status == "running",
                RunRecord.attempt_token == attempt_token,
            )
        else:
            stmt = update(RunRecord).where(
                RunRecord.id == run_id,
                RunRecord.status.in_(("queued", "running")),
            )
        res = session.execute(
            stmt.values(
                status="failed",
                error_code=error_code,
                error_detail=error[:4000],
                ended_at=now_iso,
                attempt_token=None,
                lease_expires_at=None,
            )
        )
        return res.rowcount == 1

    @staticmethod
    def cancel(session: Session, run_id: str, *, now: Optional[datetime] = None) -> bool:
        now_iso = RunRepo._iso(now)
        res = session.execute(
            update(RunRecord)
            .where(
                RunRecord.id == run_id,
                RunRecord.status.in_(("queued", "running")),
            )
            .values(
                status="cancelled",
                ended_at=now_iso,
                attempt_token=None,
                lease_expires_at=None,
            )
        )
        return res.rowcount == 1

    @staticmethod
    def is_owned_running(session: Session, run_id: str, attempt_token: str) -> bool:
        run = session.get(RunRecord, run_id)
        return (
            run is not None
            and run.status == "running"
            and run.attempt_token == attempt_token
        )


# ---------------------------------------------------------------------------
# Review Events (Phase 4.3)
# ---------------------------------------------------------------------------

class ReviewRepo:

    @staticmethod
    def get_by_idempotency_key(
        session: Session, package_id: str, run_id: str, idempotency_key: str
    ) -> Optional[ReviewEvent]:
        return session.scalar(
            select(ReviewEvent).where(
                ReviewEvent.package_id == package_id,
                ReviewEvent.run_id == run_id,
                ReviewEvent.idempotency_key == idempotency_key,
            )
        )

    @staticmethod
    def list_for_run(session: Session, package_id: str, run_id: str) -> list[ReviewEvent]:
        return list(session.scalars(
            select(ReviewEvent)
            .where(ReviewEvent.package_id == package_id, ReviewEvent.run_id == run_id)
            .order_by(ReviewEvent.created_at.asc(), ReviewEvent.id.asc())
        ))

    @staticmethod
    def latest_revision_for_run(session: Session, package_id: str, run_id: str) -> int:
        events = ReviewRepo.list_for_run(session, package_id, run_id)
        if not events:
            return 1
        return max(e.report_revision for e in events)

    @staticmethod
    def create(
        session: Session,
        *,
        package_id: str,
        run_id: str,
        target_key: str,
        action: str,
        selected_candidate_id: Optional[str] = None,
        selected_relation_id: Optional[str] = None,
        prior_interpretation: Optional[dict] = None,
        new_interpretation: Optional[dict] = None,
        rationale: Optional[str] = None,
        actor_label: str = "local_reviewer",
        base_fingerprint: Optional[str] = None,
        report_revision: int = 1,
        idempotency_key: Optional[str] = None,
    ) -> ReviewEvent:
        ev = ReviewEvent(
            package_id=package_id,
            run_id=run_id,
            target_key=target_key,
            action=action,
            selected_candidate_id=selected_candidate_id,
            selected_relation_id=selected_relation_id,
            prior_interpretation=json.dumps(prior_interpretation) if prior_interpretation is not None else None,
            new_interpretation=json.dumps(new_interpretation) if new_interpretation is not None else None,
            rationale=rationale,
            actor_label=actor_label,
            base_fingerprint=base_fingerprint,
            report_revision=report_revision,
            idempotency_key=idempotency_key,
        )
        session.add(ev)
        return ev
