"""FastAPI router for tender package management (Phase 4.1).

Provides ``/tenders`` and ``/tenders/{id}/...`` endpoints alongside the
existing ``/jobs`` routes.

Deployment boundary
-------------------
This API assumes one trusted local operator on a single machine.
Ownership of nested resources is enforced server-side by checking that the
document/run belongs to the requested package.

Reliability architecture
------------------------
* SQLite (``run_records``) is the authoritative work queue; an in-process
  ``threading.Event`` only wakes the single sequential worker immediately.
* Runs capture an immutable, fingerprinted ``input_manifest`` at creation time
  and hydrate frozen Python dataclasses inside short DB transactions before
  closing the session.  Live ORM objects never cross into OCR or inference.
* Atomic claim (``UPDATE ... WHERE id = ? AND status = 'queued'``) + per-attempt
  ``attempt_token`` prevent duplicate execution, stale progress/failure writes,
  and post-cancellation report publication.
* Results are written to a per-attempt temporary file, flushed/fsynced,
  atomically replaced, and published in one guarded DB transaction.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from storage.database import session_scope
from storage.models import _now_utc
from storage.repository import (
    ChecklistRepo,
    DocumentRepo,
    PackageRepo,
    ReviewRepo,
    RunRepo,
)
from tender_extraction.i18n import t, validate_language

logger = logging.getLogger("uvicorn")

router = APIRouter(prefix="/tenders", tags=["tenders"])

# ---------------------------------------------------------------------------
# Configuration (resolved dynamically where needed for test isolation)
# ---------------------------------------------------------------------------

UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

SUPPORTED_SUFFIXES = {".pdf", ".docx", ".xlsx", ".xls", ".csv", ".jpg", ".jpeg", ".png", ".zip"}
ANALYZABLE_SUFFIXES = {".pdf", ".docx", ".xlsx", ".xls", ".csv", ".jpg", ".jpeg", ".png"}
SUPPORTED_ROLES = {
    "main_bid", "terms", "technical_spec", "financial_boq",
    "eligibility", "amendment", "submission_form", "supporting", "unknown",
}
_MAX_FILE_BYTES = 50 * 1024 * 1024    # 50 MiB per source
_MAX_PKG_BYTES = 150 * 1024 * 1024    # 150 MiB uploaded per package

PARSER_VERSION = "4.1.0"
POLICY_VERSION = 1

HEARTBEAT_INTERVAL_SECONDS = float(os.getenv("TENDERAUDIT_HEARTBEAT_SECONDS", "10"))
LEASE_SECONDS = int(os.getenv("TENDERAUDIT_LEASE_SECONDS", "120"))
MAX_ATTEMPTS = int(os.getenv("TENDERAUDIT_MAX_ATTEMPTS", "3"))
POLL_INTERVAL_SECONDS = float(os.getenv("TENDERAUDIT_POLL_SECONDS", "0.5"))

# ---------------------------------------------------------------------------
# Single sequential worker lifecycle state
# ---------------------------------------------------------------------------

_worker_lock = threading.Lock()
_worker_thread: Optional[threading.Thread] = None
_worker_stop_event = threading.Event()
_worker_wake_event = threading.Event()


# ---------------------------------------------------------------------------
# Immutable worker input snapshots (plain Python, never ORM objects)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ManifestDocumentSnapshot:
    document_id: str
    stored_file_id: str
    sha256: str
    storage_key: str
    display_name: str
    media_type: Optional[str]
    role: str
    role_source: str
    included: bool


@dataclass(frozen=True)
class RunInputSnapshot:
    schema_version: int
    run_id: str
    package_id: str
    manifest_fingerprint: str
    mode: str
    language: str
    parser_version: str
    policy_version: int
    runtime_settings: dict[str, Any]
    documents: tuple[ManifestDocumentSnapshot, ...]


class PermanentRunError(RuntimeError):
    """Non-retryable run failure (missing/invalid input or unsupported mode)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class RunCancelledError(RuntimeError):
    """Raised when a run is cancelled or superseded mid-execution."""


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class CreateTenderRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=400)
    bid_reference: Optional[str] = Field(default=None, max_length=200)
    language: str = Field(default="en", max_length=10)
    default_mode: str = Field(default="quick", pattern="^(quick|full)$")


class PatchTenderRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=400)
    bid_reference: Optional[str] = Field(default=None, max_length=200)
    language: Optional[str] = Field(default=None, max_length=10)
    default_mode: Optional[str] = Field(default=None, pattern="^(quick|full)$")


class PatchDocumentRequest(BaseModel):
    role: Optional[str] = Field(default=None, max_length=64)
    included: Optional[bool] = None


class StartRunRequest(BaseModel):
    mode: str = Field(default="quick", pattern="^(quick|full)$")
    language: Optional[str] = Field(default=None, max_length=10)
    idempotency_key: Optional[str] = Field(default=None, max_length=128)
    as_of_date: Optional[str] = Field(default=None, max_length=32)


class PatchChecklistRequest(BaseModel):
    completed: bool
    notes: Optional[str] = Field(default=None, max_length=1000)


class ReviewActionRequest(BaseModel):
    target_key: str = Field(min_length=1, max_length=256)
    action: str = Field(
        pattern="^(select_candidate|confirm_relation|reject_relation|provisional_interpretation|defer|revert)$"
    )
    selected_candidate_id: Optional[str] = Field(default=None, max_length=128)
    selected_relation_id: Optional[str] = Field(default=None, max_length=128)
    new_interpretation: Optional[dict[str, Any]] = None
    rationale: str = Field(default="", max_length=2000)
    expected_revision: int = Field(default=1, ge=1)
    idempotency_key: Optional[str] = Field(default=None, max_length=128)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    language: Optional[str] = Field(default=None, max_length=10)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _require_package(session, package_id: str):
    pkg = PackageRepo.get(session, package_id)
    if pkg is None:
        raise HTTPException(status_code=404, detail="Tender package not found.")
    return pkg


def _require_document(session, package_id: str, doc_id: str):
    doc = DocumentRepo.get_document(session, doc_id)
    if doc is None or doc.package_id != package_id:
        raise HTTPException(status_code=404, detail="Document not found in this package.")
    return doc


def _require_run(session, package_id: str, run_id: str):
    run = RunRepo.get(session, run_id)
    if run is None or run.package_id != package_id:
        raise HTTPException(status_code=404, detail="Run not found in this package.")
    return run


def _sha256_of_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(64 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _safe_storage_key(sha256_prefix: str, display_name: str) -> str:
    """Return a safe, stable storage key (relative to uploads/)."""
    suffix = Path(display_name).suffix.lower()
    return f"{sha256_prefix}{suffix}"


def _resolve_upload_path(storage_key: str) -> Path:
    """Resolve an internal storage_key strictly beneath UPLOAD_DIR."""
    root = UPLOAD_DIR.resolve()
    candidate = (root / storage_key).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise PermanentRunError("INVALID_STORAGE_KEY", "Invalid internal file reference.") from exc
    return candidate


def _pkg_summary(pkg, session) -> dict:
    docs = DocumentRepo.list_documents(session, pkg.id)
    runs = RunRepo.list_for_package(session, pkg.id)
    archive_outcomes = json.loads(pkg.archive_outcomes) if getattr(pkg, "archive_outcomes", None) else []
    return {
        "id": pkg.id,
        "title": pkg.title,
        "bid_reference": pkg.bid_reference,
        "language": pkg.language,
        "default_mode": getattr(pkg, "default_mode", "quick"),
        "archive_outcomes": archive_outcomes,
        "lifecycle_state": pkg.lifecycle_state,
        "document_count": len([d for d in docs if d.included]),
        "latest_run_id": pkg.latest_run_id,
        "run_count": len(runs),
        "created_at": pkg.created_at,
        "updated_at": pkg.updated_at,
    }


def _run_summary(run) -> dict:
    return {
        "id": run.id,
        "package_id": run.package_id,
        "mode": run.mode,
        "status": run.status,
        "progress": run.progress,
        "progress_message": run.progress_message,
        "attempt_count": run.attempt_count,
        "error_code": run.error_code,
        "error_detail": run.error_detail,
        "manifest_fingerprint": run.manifest_fingerprint,
        "parent_run_id": getattr(run, "parent_run_id", None),
        "revision_number": getattr(run, "revision_number", 1),
        "result_path": None,  # never expose filesystem paths
        "language": run.language,
        "started_at": run.started_at,
        "ended_at": run.ended_at,
        "created_at": run.created_at,
    }


def _build_manifest_payload(
    *,
    package_id: str,
    mode: str,
    language: str,
    docs: list,
) -> tuple[dict[str, Any], str]:
    """Build an immutable ordered manifest dict and its SHA-256 fingerprint."""
    from tender_extraction.config import config

    doc_entries = []
    for d in docs:
        if not d.included:
            continue
        if d.stored_file is None:
            raise HTTPException(
                status_code=409,
                detail=f"Document '{d.display_name}' is missing stored file metadata.",
            )
        doc_entries.append({
            "document_id": d.id,
            "stored_file_id": d.stored_file_id,
            "sha256": d.stored_file.sha256,
            "storage_key": d.stored_file.storage_key,
            "display_name": d.display_name,
            "media_type": d.stored_file.media_type,
            "role": d.role,
            "role_source": d.role_source,
            "included": bool(d.included),
        })

    manifest = {
        "schema_version": 1,
        "package_id": package_id,
        "mode": mode,
        "language": language,
        "parser_version": PARSER_VERSION,
        "policy_version": POLICY_VERSION,
        "runtime_settings": {
            "ocr_backend": os.getenv("OCR_BACKEND", getattr(config.ocr, "backend", "tesseract")),
            "llm_provider": "none" if mode == "quick" else getattr(config.llm, "provider", "auto"),
        },
        "documents": doc_entries,
        "excluded_count": len([d for d in docs if not d.included]),
    }
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return manifest, fingerprint


def _hydrate_snapshot(session, run) -> RunInputSnapshot:
    """Convert a claimed RunRecord into an immutable RunInputSnapshot inside a session."""
    if not run.input_manifest:
        raise PermanentRunError(
            "MANIFEST_MISSING",
            "Run has no input manifest and must be resubmitted.",
        )

    raw = json.loads(run.input_manifest)
    if isinstance(raw, dict) and "documents" in raw:
        docs_tuple = tuple(
            ManifestDocumentSnapshot(
                document_id=item["document_id"],
                stored_file_id=item["stored_file_id"],
                sha256=item["sha256"],
                storage_key=item["storage_key"],
                display_name=item["display_name"],
                media_type=item.get("media_type"),
                role=item.get("role", "unknown"),
                role_source=item.get("role_source", "auto"),
                included=bool(item.get("included", True)),
            )
            for item in raw["documents"]
        )
        return RunInputSnapshot(
            schema_version=int(raw.get("schema_version", 1)),
            run_id=run.id,
            package_id=run.package_id,
            manifest_fingerprint=run.manifest_fingerprint or "",
            mode=raw.get("mode", run.mode),
            language=raw.get("language", run.language),
            parser_version=raw.get("parser_version", PARSER_VERSION),
            policy_version=int(raw.get("policy_version", POLICY_VERSION)),
            runtime_settings=dict(raw.get("runtime_settings") or {}),
            documents=docs_tuple,
        )

    # Legacy minimal manifest fallback: reconstruct only if IDs and hashes verify
    doc_ids = raw.get("document_ids") if isinstance(raw, dict) else None
    sha_map = raw.get("sha256s") if isinstance(raw, dict) else None
    if not doc_ids or not isinstance(sha_map, dict):
        raise PermanentRunError(
            "MANIFEST_INCOMPLETE",
            "Historical run manifest is incomplete; please submit a new run.",
        )

    all_docs = {d.id: d for d in DocumentRepo.list_documents(session, run.package_id)}
    reconstructed: list[ManifestDocumentSnapshot] = []
    for doc_id in doc_ids:
        doc = all_docs.get(doc_id)
        if doc is None or doc.stored_file is None or doc.stored_file.sha256 != sha_map.get(doc_id):
            raise PermanentRunError(
                "MANIFEST_INCOMPLETE",
                "Historical run inputs changed or are missing; please submit a new run.",
            )
        reconstructed.append(
            ManifestDocumentSnapshot(
                document_id=doc.id,
                stored_file_id=doc.stored_file_id,
                sha256=doc.stored_file.sha256,
                storage_key=doc.stored_file.storage_key,
                display_name=doc.display_name,
                media_type=doc.stored_file.media_type,
                role=doc.role,
                role_source=doc.role_source,
                included=True,
            )
        )
    return RunInputSnapshot(
        schema_version=1,
        run_id=run.id,
        package_id=run.package_id,
        manifest_fingerprint=run.manifest_fingerprint or "",
        mode=run.mode,
        language=run.language,
        parser_version=PARSER_VERSION,
        policy_version=POLICY_VERSION,
        runtime_settings={},
        documents=tuple(reconstructed),
    )


# ---------------------------------------------------------------------------
# Worker lifecycle & durable execution
# ---------------------------------------------------------------------------

def start_worker() -> None:
    """Start the single sequential tender worker thread if not already running."""
    global _worker_thread
    with _worker_lock:
        if _worker_thread is not None and _worker_thread.is_alive():
            return
        _worker_stop_event.clear()
        _worker_wake_event.clear()
        _worker_thread = threading.Thread(
            target=_tender_worker,
            daemon=True,
            name="tenderaudit-tender-worker",
        )
        _worker_thread.start()


def stop_worker(timeout: float = 5.0) -> None:
    """Signal the tender worker to stop and wait for clean shutdown."""
    global _worker_thread
    with _worker_lock:
        t_ref = _worker_thread
        if t_ref is None:
            return
        _worker_stop_event.set()
        _worker_wake_event.set()
    t_ref.join(timeout=timeout)
    with _worker_lock:
        if _worker_thread is t_ref and not t_ref.is_alive():
            _worker_thread = None


def _wake_worker() -> None:
    start_worker()
    _worker_wake_event.set()


def _ensure_worker() -> None:
    start_worker()


def _reclaim_stale_runs() -> None:
    try:
        with session_scope() as session:
            recovered = RunRepo.reclaim_stale(
                session,
                lease_seconds=LEASE_SECONDS,
                max_attempts=MAX_ATTEMPTS,
            )
            if recovered:
                session.commit()
                logger.info(
                    "Recovered %d stale tender run(s) from previous worker lease.",
                    len(recovered),
                )
    except Exception:
        logger.warning("Failed to reclaim stale runs", exc_info=True)


def _tender_worker() -> None:
    """Sequential worker polling SQLite as the authoritative work queue."""
    _reclaim_stale_runs()
    last_reclaim = time.monotonic()

    while not _worker_stop_event.is_set():
        claimed_snapshot: Optional[RunInputSnapshot] = None
        attempt_token: Optional[str] = None
        claimed_run_id: Optional[str] = None

        try:
            now_mono = time.monotonic()
            if now_mono - last_reclaim >= max(1.0, HEARTBEAT_INTERVAL_SECONDS):
                _reclaim_stale_runs()
                last_reclaim = now_mono

            token = uuid.uuid4().hex
            with session_scope() as session:
                run = RunRepo.claim_next(
                    session,
                    attempt_token=token,
                    lease_seconds=LEASE_SECONDS,
                )
                if run is not None:
                    claimed_run_id = run.id
                    attempt_token = token
                    try:
                        claimed_snapshot = _hydrate_snapshot(session, run)
                    except PermanentRunError as exc:
                        RunRepo.fail(
                            session,
                            run.id,
                            str(exc),
                            error_code=exc.code,
                            attempt_token=token,
                        )
                        claimed_snapshot = None
                    session.commit()
        except Exception:
            logger.error("Error polling/claiming tender run", exc_info=True)
            claimed_snapshot = None

        if claimed_snapshot is not None and attempt_token is not None:
            _execute_run(claimed_snapshot, attempt_token)
            continue

        if claimed_run_id is not None:
            # Claimed but failed hydration; loop immediately for next queued item
            continue

        _worker_wake_event.wait(timeout=POLL_INTERVAL_SECONDS)
        _worker_wake_event.clear()


def _is_cancelled_or_stale(run_id: str, attempt_token: str) -> bool:
    with session_scope() as session:
        return not RunRepo.is_owned_running(session, run_id, attempt_token)


def _update_progress_guarded(run_id: str, attempt_token: str, pct: int, msg: str) -> None:
    with session_scope() as session:
        ok = RunRepo.update_progress(
            session,
            run_id,
            pct,
            msg,
            attempt_token=attempt_token,
            lease_seconds=LEASE_SECONDS,
        )
        session.commit()
    if not ok:
        raise RunCancelledError(f"Run {run_id} was cancelled or lease lost.")


def _flag_unverified_terms(terms: dict) -> list[str]:
    """A prose mention is never sufficient to grant a bidder an exemption."""
    warnings = []
    for entry in terms["exemptions"]:
        if entry.get("kind") == "clause" and entry.get("status") == "allowed":
            entry.update(status="ambiguous", verification_status="review_required")
            warnings.append("Check beneficiary, supporting proof and exclusions in the original exemption clause.")
    for row in terms["eligibility_requirements"]:
        if row["category"] == "similar_work" and not row.get("time_scope"):
            row["verification_status"] = "review_required"
            warnings.append("Check the exact period and scope of similar work against the source.")
    return list(dict.fromkeys(warnings))


def _permission_status(
    rows: list[dict[str, Any]], *, require_proof: bool = False
) -> str:
    if not rows:
        return "not_stated"
    statuses = {row.get("status") for row in rows}
    if "conflict" in statuses:
        return "conflict"
    if "ambiguous" in statuses:
        return "ambiguous"
    if any(row.get("verification_status") == "review_required" for row in rows):
        return "ambiguous"
    positive = statuses.intersection({"allowed", "conditional"})
    if positive and "not_allowed" in statuses:
        return "conflict"
    if statuses == {"not_allowed"}:
        return "not_allowed"
    if statuses == {"not_stated"}:
        return "not_stated"
    if not positive or not statuses.issubset({"allowed", "conditional"}):
        return "ambiguous"
    if require_proof and not any(
        row.get("required_proof")
        and (row.get("status") == "allowed" or row.get("conditions"))
        for row in rows
    ):
        return "ambiguous"
    return "conditional" if "conditional" in statuses else "allowed"


def _permission_summary(rows: list[dict[str, Any]], *, require_proof: bool = False):
    status = _permission_status(rows, require_proof=require_proof)
    if status == "not_allowed":
        return False
    if status in {"allowed", "conditional"}:
        return True
    return None


def _synchronize_exemption_summaries(report: dict[str, Any]) -> None:
    """Replace unsupported AI exemption booleans with source-backed results."""
    exemptions = report.get("exemptions", [])
    table_rows = [row for row in exemptions if row.get("kind") == "table"]
    eligibility = report.get("eligibility_criteria")
    if isinstance(eligibility, dict) or table_rows:
        if not isinstance(eligibility, dict):
            eligibility = {}
            report["eligibility_criteria"] = eligibility
        fields = {
            "experience": (
                "mse_experience_relaxation",
                "mse_experience_relaxation_status",
            ),
            "turnover": (
                "mse_turnover_relaxation",
                "mse_turnover_relaxation_status",
            ),
        }
        for scope, (field, status_field) in fields.items():
            rows = [
                row for row in table_rows
                if row.get("beneficiary") == "mse"
                and scope in row.get("requirements", [])
            ]
            eligibility[field] = _permission_summary(rows)
            eligibility[status_field] = _permission_status(rows)

    emd_rows = [
        row for row in exemptions
        if "emd" in row.get("requirements", [])
    ]
    emd = report.get("emd_and_exemptions")
    if isinstance(emd, dict) or emd_rows:
        if not isinstance(emd, dict):
            emd = {}
            report["emd_and_exemptions"] = emd
        for beneficiary, field, status_field in (
            ("mse", "mse_exemption_allowed", "mse_exemption_status"),
            ("startup", "startup_exemption_allowed", "startup_exemption_status"),
        ):
            rows = [row for row in emd_rows if row.get("beneficiary") == beneficiary]
            emd[field] = _permission_summary(rows, require_proof=True)
            emd[status_field] = _permission_status(rows, require_proof=True)
        if emd_rows:
            emd["exemption_conditions"] = list(dict.fromkeys(
                condition
                for row in emd_rows
                if row.get("status") in {"allowed", "conditional"}
                for condition in row.get("conditions", [])
            ))


def _checklist_item_key(document_id: str, label: str) -> str:
    """Return a Unicode-safe deterministic checklist key."""
    normalized = " ".join(label.strip().split())
    # The checklist extractor expands the short label emitted by PDF evidence.
    # Preserve the original label and quote on each record.
    if normalized.casefold() in {"gst registration", "gst registration certificate"}:
        normalized = "GST Registration"
    slug = re.sub(r"[^\w]+", "_", normalized.lower(), flags=re.UNICODE).strip("_")[:48]
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:10]
    prefix = slug or "obligation"
    return f"{document_id}:{prefix}_{digest}"


def _sanitize_error_message(raw: str, *, correlation_id: Optional[str] = None) -> str:
    """Strip filesystem paths and truncate error text before persisting or returning."""
    cleaned = re.sub(r"[A-Za-z]:\\[^\s'\"]+", "[path]", raw)
    cleaned = re.sub(r"(?:/[\w.\-]+){2,}", "[path]", cleaned)
    cleaned = cleaned.strip()[:400] or "Processing failed."
    if correlation_id:
        return f"{cleaned} (ref: {correlation_id})"
    return cleaned


def _run_quick_review_package(
    snapshot: RunInputSnapshot,
    attempt_token: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute Quick review across every included supported document in the manifest."""
    from ingestion.package_adapter import extract_document_package_data
    from tender_extraction.evidence import GROUPS
    from tender_extraction.reconciliation import candidates_from_evidence, reconcile

    included_docs = [d for d in snapshot.documents if d.included]
    if not included_docs:
        raise PermanentRunError("NO_INCLUDED_DOCUMENTS", "Package has no included documents.")

    all_evidence: list[dict[str, Any]] = []
    all_boq_items: list[dict[str, Any]] = []
    all_candidates = []
    doc_outcomes: list[dict[str, Any]] = []
    review_notes: list[str] = []
    ocr_gaps: list[dict[str, Any]] = []
    checklist_specs: list[dict[str, Any]] = []
    seen_checklist_keys: set[str] = set()

    analyzed_count = 0
    empty_evidence_count = 0
    unsupported_count = 0
    failed_count = 0
    total_docs = len(included_docs)

    for idx, doc in enumerate(included_docs):
        if _is_cancelled_or_stale(snapshot.run_id, attempt_token):
            raise RunCancelledError("Run cancelled before document processing.")

        pct = 10 + int((idx / max(total_docs, 1)) * 75)
        _update_progress_guarded(
            snapshot.run_id,
            attempt_token,
            pct,
            f"Analyzing {doc.display_name} ({idx + 1}/{total_docs})…",
        )

        suffix = Path(doc.display_name).suffix.lower()
        t0 = time.monotonic()

        if suffix not in ANALYZABLE_SUFFIXES:
            unsupported_count += 1
            doc_outcomes.append({
                "document_id": doc.document_id,
                "display_name": doc.display_name,
                "role": doc.role,
                "status": "unsupported",
                "stage": "preflight",
                "duration_ms": int((time.monotonic() - t0) * 1000),
                "extracted_evidence_count": 0,
                "error": (
                    f"Format '{suffix or 'unknown'}' is not supported for extraction."
                ),
            })
            continue

        try:
            file_path = _resolve_upload_path(doc.storage_key)
            if not file_path.is_file():
                raise PermanentRunError(
                    "INPUT_MISSING",
                    f"Stored file for '{doc.display_name}' is missing on disk.",
                )
            actual_hash = _sha256_of_file(file_path)
            if actual_hash != doc.sha256:
                raise PermanentRunError(
                    "INPUT_HASH_MISMATCH",
                    f"Stored file for '{doc.display_name}' failed SHA-256 integrity check.",
                )

            extracted = extract_document_package_data(
                file_path,
                document_id=doc.document_id,
                display_name=doc.display_name,
            )
            unreadable_pages = extracted.get("unreadable_pages", [])
            if unreadable_pages:
                ocr_gaps.append({
                    "document_id": doc.document_id,
                    "display_name": doc.display_name,
                    "pages": unreadable_pages,
                    "message": (
                        f"Scanned page(s) {unreadable_pages} in '{doc.display_name}' "
                        "produced no OCR text. Install Tesseract with eng+hin tessdata "
                        "and set OCR_BACKEND=tesseract."
                    ),
                })

            doc_ev_raw = extracted.get("evidence", [])
            doc_ev_tagged: list[dict[str, Any]] = []

            for ev_idx, ev in enumerate(doc_ev_raw):
                ev_copy = dict(ev)
                ev_id = f"{doc.document_id}:ev:{ev_idx}"
                ev_copy["evidence_id"] = ev_id
                ev_copy["document_id"] = doc.document_id
                ev_copy["document_name"] = doc.display_name
                src = dict(ev_copy.get("source") or {})
                src["document_id"] = doc.document_id
                src["document_name"] = doc.display_name
                ev_copy["source"] = src
                doc_ev_tagged.append(ev_copy)
                all_evidence.append(ev_copy)

                if ev_copy.get("field") == "document":
                    item_key = _checklist_item_key(doc.document_id, str(ev_copy.get("value", "")))
                    if item_key not in seen_checklist_keys:
                        seen_checklist_keys.add(item_key)
                        checklist_specs.append({
                            "item_key": item_key,
                            "label": str(ev_copy.get("value", "")),
                            "evidence_ref": {
                                "evidence_id": ev_id,
                                "document_id": doc.document_id,
                                "document_name": doc.display_name,
                                "page": src.get("page"),
                                "exact_text": src.get("exact_text"),
                            },
                        })

            doc_boq = extracted.get("boq_items", [])
            all_boq_items.extend(doc_boq)

            scalar_ev = [e for e in doc_ev_tagged if e.get("field") != "document"]
            if scalar_ev:
                cands = candidates_from_evidence(scalar_ev, doc.document_id)
                for c, ev_item in zip(cands, scalar_ev):
                    c.evidence_ids = [ev_item["evidence_id"]]
                all_candidates.extend(cands)

            for note in extracted.get("review_notes", []):
                prefixed = f"[{doc.display_name}] {note}"
                if prefixed not in review_notes:
                    review_notes.append(prefixed)

            analyzed_count += 1
            total_doc_items = len(doc_ev_tagged) + len(doc_boq)
            if total_doc_items == 0:
                empty_evidence_count += 1
                doc_status = "no_evidence"
            elif unreadable_pages:
                doc_status = "partial"
            else:
                doc_status = "analyzed"

            doc_outcomes.append({
                "document_id": doc.document_id,
                "display_name": doc.display_name,
                "role": doc.role,
                "status": doc_status,
                "stage": "evidence_extraction",
                "duration_ms": int((time.monotonic() - t0) * 1000),
                "extracted_evidence_count": len(doc_ev_tagged),
                "extracted_boq_count": len(doc_boq),
                "unreadable_pages": unreadable_pages,
                "error": None,
            })
        except PermanentRunError:
            raise
        except Exception as exc:
            failed_count += 1
            corr_id = uuid.uuid4().hex[:8]
            logger.warning(
                "Quick review failed [%s] for doc %s (%s): %s",
                corr_id, doc.document_id, doc.display_name, exc,
            )
            doc_outcomes.append({
                "document_id": doc.document_id,
                "display_name": doc.display_name,
                "role": doc.role,
                "status": "failed",
                "stage": "ingestion",
                "duration_ms": int((time.monotonic() - t0) * 1000),
                "extracted_evidence_count": 0,
                "extracted_boq_count": 0,
                "error": _sanitize_error_message(str(exc), correlation_id=corr_id),
            })

        if _is_cancelled_or_stale(snapshot.run_id, attempt_token):
            raise RunCancelledError("Run cancelled after document processing.")

    if analyzed_count == 0:
        reasons = "; ".join(
            f"{d['display_name']}: {d['error']}" for d in doc_outcomes if d.get("error")
        ) or "No supported documents could be analyzed."
        raise PermanentRunError("NO_ANALYZED_DOCUMENTS", reasons)

def _assemble_package_report(
    *,
    snapshot: RunInputSnapshot,
    mode: str,
    included_docs: list[ManifestDocumentSnapshot],
    all_evidence: list[dict[str, Any]],
    all_candidates: list[Any],
    all_instructions: list[Any],
    all_boq_items: list[dict[str, Any]],
    all_specs: list[dict[str, Any]],
    all_locations: list[dict[str, Any]],
    all_red_flags: list[dict[str, Any]],
    scope_summaries: list[str],
    checklist_specs: list[dict[str, Any]],
    doc_outcomes: list[dict[str, Any]],
    review_notes: list[str],
    ocr_gaps: list[dict[str, Any]],
    analyzed_count: int,
    empty_evidence_count: int,
    unsupported_count: int,
    failed_count: int,
    model_sections: Optional[dict[str, Any]] = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Shared report assembly used identically by Quick and Full modes (4.3A)."""
    from tender_extraction.evidence import GROUPS
    from tender_extraction.reconciliation import resolve_package

    pkg_resolutions = resolve_package(
        all_candidates,
        all_instructions,
        reviewer_events=(),
        policy_version=snapshot.policy_version,
    )
    res_dicts = [asdict(r) for r in pkg_resolutions]
    res_by_field = {
        r.field: r for r in pkg_resolutions
        if r.lot is None and r.subject == "bidder"
    }

    sections: dict[str, dict[str, Any]] = {}
    for group_name, keys in GROUPS.items():
        section: dict[str, Any] = {}
        group_source = None
        for key in keys:
            res = res_by_field.get(key)
            if res is None:
                continue
            if res.status == "RESOLVED":
                section[key] = res.effective_value
                for ev in all_evidence:
                    if ev["field"] == key and ev["value"] == res.effective_value:
                        if key != "epbg_percentage" and group_source is None:
                            group_source = ev.get("source")
                        break
                if key == "emd_amount":
                    section["emd_required"] = True
                    section["currency"] = "INR"
                elif key == "emd_required" and res.effective_value is False:
                    section["emd_amount"] = None
            elif res.status == "WITHDRAWN":
                section[key] = None
            else:
                section[key] = None
                msg = f"Field '{key}' has {res.status.lower()} values; human review required."
                if msg not in review_notes:
                    review_notes.append(msg)

        if group_name == "emd_and_exemptions":
            emd_res = res_by_field.get("emd_amount")
            emd_req_res = res_by_field.get("emd_required")
            if (emd_res and emd_res.blocking) or (emd_req_res and emd_req_res.blocking):
                section["source"] = None
            elif group_source:
                section["source"] = group_source
        elif group_source:
            section["source"] = group_source

        if section:
            sections[group_name] = section

    # Merge any non-conflicting model-provided metadata/eligibility fields in Full mode
    if model_sections:
        for sec_name in ("metadata", "emd_and_exemptions", "eligibility_criteria"):
            m_sec = model_sections.get(sec_name)
            if isinstance(m_sec, dict):
                cur = sections.setdefault(sec_name, {})
                for k, v in m_sec.items():
                    if k not in cur and v is not None:
                        # Do not overwrite blocked/conflicting EMD fields
                        if sec_name == "emd_and_exemptions" and any(
                            r.blocking for r in pkg_resolutions if r.field in ("emd_required", "emd_amount")
                        ) and k in ("emd_required", "emd_amount"):
                            continue
                        cur[k] = v

    if "annual_turnover" in res_by_field and "min_avg_annual_turnover" in res_by_field:
        note = "Package contains both average annual turnover and per-year annual turnover clauses; kept separate."
        if note not in review_notes:
            review_notes.append(note)

    for gap in ocr_gaps:
        if gap["message"] not in review_notes:
            review_notes.append(gap["message"])

    if len(all_evidence) == 0 and len(all_boq_items) == 0:
        empty_note = t("report.no_recognized_requirements", snapshot.language)
        if empty_note not in review_notes:
            review_notes.append(empty_note)

    # Separate processing_status, extraction_coverage, and review_status (4.3A)
    excluded_count = len([d for d in snapshot.documents if not d.included])
    processing_complete = (
        analyzed_count == len(included_docs)
        and failed_count == 0
        and unsupported_count == 0
        and len(ocr_gaps) == 0
    )
    has_extracted_content = bool(all_evidence or all_boq_items or any(d.get("structured_count") for d in doc_outcomes))
    gaps = [gap for d in doc_outcomes for gap in d.get("extraction_gaps", [])]
    coverage_complete = processing_complete and empty_evidence_count == 0 and has_extracted_content and not gaps

    blocking_reasons: list[dict[str, str]] = []
    for r in pkg_resolutions:
        if r.blocking:
            blocking_reasons.append({
                "code": r.reason_code,
                "target_key": r.target_key,
                "field": r.field,
                "lot": r.lot or "",
                "message": r.rationale,
            })
    if not has_extracted_content:
        blocking_reasons.append({
            "code": "NO_RECOGNIZED_REQUIREMENTS",
            "target_key": "package",
            "field": "package",
            "lot": "",
            "message": t("report.no_recognized_requirements", snapshot.language),
        })
    if not processing_complete:
        blocking_reasons.append({
            "code": "PARTIAL_PROCESSING_COVERAGE",
            "target_key": "package",
            "field": "package",
            "lot": "",
            "message": "Some included documents were unsupported, failed, or had unreadable scans.",
        })

    if any(r.blocking for r in pkg_resolutions):
        review_status = "blocked"
    elif not coverage_complete:
        review_status = "review_required"
    else:
        review_status = "ready"

    amendment_applied_count = sum(1 for r in pkg_resolutions if r.applied_instruction_ids)
    amendment_pending_count = sum(1 for r in pkg_resolutions if r.pending_instruction_ids)

    result = {
        "schema_version": 3,
        "mode": mode,
        "manifest_fingerprint": snapshot.manifest_fingerprint,
        "processing_status": "complete" if processing_complete else "partial",
        "extraction_coverage": "has_evidence" if has_extracted_content else "empty",
        "review_status": review_status,
        "blocking_reasons": blocking_reasons,
        "coverage": {
            "status": "complete" if coverage_complete else "partial",
            "decision_allowed": False,  # Disabled for package eligibility in Phase 4.3
            "included_count": len(included_docs),
            "analyzed_count": analyzed_count,
            "empty_evidence_count": empty_evidence_count,
            "excluded_count": excluded_count,
            "unsupported_count": unsupported_count,
            "failed_count": failed_count,
            "ocr_gaps": ocr_gaps,
            "documents": doc_outcomes,
            "extraction_gaps": gaps,
        },
        "amendment_coverage": {
            "instructions_extracted": len(all_instructions),
            "applied_count": amendment_applied_count,
            "pending_count": amendment_pending_count,
        },
        "instructions": [asdict(i) for i in all_instructions],
        "candidates": [asdict(c) for c in all_candidates],
        "effective_requirements": res_dicts,
        "resolutions": res_dicts,
        "evidence": all_evidence,
        "review_notes": review_notes,
        "metadata": sections.get("metadata"),
        "emd_and_exemptions": sections.get("emd_and_exemptions"),
        "eligibility_criteria": sections.get("eligibility_criteria"),
        "technical_specifications": all_specs,
        "scope_of_work": {"summary": "\n".join(scope_summaries)} if scope_summaries else None,
        "boq_items": all_boq_items,
        "delivery_locations": all_locations,
        "compliance_red_flags": all_red_flags,
    }
    return result, checklist_specs


def _run_quick_review_package(
    snapshot: RunInputSnapshot,
    attempt_token: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute Quick review across every included supported document in the manifest."""
    from ingestion.package_adapter import extract_document_package_data
    from tender_extraction.amendment_extractor import extract_amendments_for_document
    from tender_extraction.reconciliation import candidates_from_evidence

    included_docs = [d for d in snapshot.documents if d.included]
    if not included_docs:
        raise PermanentRunError("NO_INCLUDED_DOCUMENTS", "Package has no included documents.")

    all_evidence: list[dict[str, Any]] = []
    all_boq_items: list[dict[str, Any]] = []
    all_candidates: list[Any] = []
    all_instructions: list[Any] = []
    structured = {"eligibility_requirements": [], "exemptions": [], "document_requirements": []}
    doc_outcomes: list[dict[str, Any]] = []
    review_notes: list[str] = []
    ocr_gaps: list[dict[str, Any]] = []
    checklist_specs: list[dict[str, Any]] = []
    seen_checklist_keys: set[str] = set()

    analyzed_count = 0
    empty_evidence_count = 0
    unsupported_count = 0
    failed_count = 0
    total_docs = len(included_docs)

    for idx, doc in enumerate(included_docs):
        if _is_cancelled_or_stale(snapshot.run_id, attempt_token):
            raise RunCancelledError("Run cancelled before document processing.")

        pct = 10 + int((idx / max(total_docs, 1)) * 75)
        _update_progress_guarded(
            snapshot.run_id,
            attempt_token,
            pct,
            f"Analyzing {doc.display_name} ({idx + 1}/{total_docs})…",
        )

        suffix = Path(doc.display_name).suffix.lower()
        t0 = time.monotonic()

        if suffix not in ANALYZABLE_SUFFIXES:
            unsupported_count += 1
            doc_outcomes.append({
                "document_id": doc.document_id,
                "display_name": doc.display_name,
                "role": doc.role,
                "status": "unsupported",
                "stage": "preflight",
                "duration_ms": int((time.monotonic() - t0) * 1000),
                "extracted_evidence_count": 0,
                "error": f"Format '{suffix or 'unknown'}' is not supported for extraction.",
            })
            continue

        try:
            file_path = _resolve_upload_path(doc.storage_key)
            if not file_path.is_file():
                raise PermanentRunError("INPUT_MISSING", f"Stored file for '{doc.display_name}' is missing on disk.")
            if _sha256_of_file(file_path) != doc.sha256:
                raise PermanentRunError("INPUT_HASH_MISMATCH", f"Stored file for '{doc.display_name}' failed SHA-256 integrity check.")

            extracted = extract_document_package_data(
                file_path,
                document_id=doc.document_id,
                display_name=doc.display_name,
            )
            from tender_extraction.eligibility import extract_structured_requirements
            from tender_extraction.eligibility.exemptions import exemption_status

            pages = [{"page": block["locator"].get("page", 1), "text": block["raw_text"],
                      "is_ocr": block.get("ocr")} for block in extracted.get("blocks", [])
                     if block.get("kind") == "pdf"]
            terms = extract_structured_requirements(pages, document_id=doc.document_id)
            unreadable_pages = extracted.get("unreadable_pages", [])
            if unreadable_pages:
                ocr_gaps.append({
                    "document_id": doc.document_id,
                    "display_name": doc.display_name,
                    "pages": unreadable_pages,
                    "message": (
                        f"Scanned page(s) {unreadable_pages} in '{doc.display_name}' "
                        "produced no OCR text. Install Tesseract with eng+hin tessdata "
                        "and set OCR_BACKEND=tesseract."
                    ),
                })

            # Extract deterministic amendment instructions
            text_pages = [
                b.get("raw_text", "")
                for b in extracted.get("blocks", [])
                if b.get("kind") == "pdf"
            ] or None
            doc_insts = extract_amendments_for_document(
                file_path,
                document_id=doc.document_id,
                display_name=doc.display_name,
                role=doc.role,
                text_pages=text_pages,
            )
            all_instructions.extend(doc_insts)

            doc_ev_raw = extracted.get("evidence", [])
            doc_ev_tagged: list[dict[str, Any]] = []

            for ev_idx, ev in enumerate(doc_ev_raw):
                ev_copy = dict(ev)
                ev_id = f"{doc.document_id}:ev:{ev_idx}"
                ev_copy["evidence_id"] = ev_id
                ev_copy["document_id"] = doc.document_id
                ev_copy["document_name"] = doc.display_name
                src = dict(ev_copy.get("source") or {})
                src["document_id"] = doc.document_id
                src["document_name"] = doc.display_name
                ev_copy["source"] = src
                doc_ev_tagged.append(ev_copy)
                all_evidence.append(ev_copy)

                if ev_copy.get("field") == "document":
                    item_key = _checklist_item_key(doc.document_id, str(ev_copy.get("value", "")))
                    if item_key not in seen_checklist_keys:
                        seen_checklist_keys.add(item_key)
                        checklist_specs.append({
                            "item_key": item_key,
                            "label": str(ev_copy.get("value", "")),
                            "evidence_ref": {
                                "evidence_id": ev_id,
                                "document_id": doc.document_id,
                                "document_name": doc.display_name,
                                "page": src.get("page"),
                                "exact_text": src.get("exact_text"),
                            },
                        })

            doc_boq = extracted.get("boq_items", [])
            all_boq_items.extend(doc_boq)

            # Skip scalar candidate emission for amendment documents so their "before" values
            # don't pollute base candidates (instructions carry old_value -> new_value).
            from tender_extraction.hindi import notice_pages, extraction_gaps

            notices = notice_pages(text_pages or [])
            gaps = extraction_gaps(text_pages or [], doc_ev_tagged, notices)
            gaps.extend(terms["review_notes"])
            gaps.extend(_flag_unverified_terms(terms))
            if any(r.get("applicability") == "ambiguous" for r in terms["eligibility_requirements"]):
                gaps.append("Compare repeated similar-work clauses before applying individual thresholds.")
            for group, rows in structured.items():
                entries = terms["checklist" if group == "document_requirements" else group]
                for entry in entries:
                    entry.update(document_name=doc.display_name, document_id=doc.document_id)
                    if doc.role == "amendment" or doc_insts:
                        entry["verification_status"] = "review_required"
                    rows.append(entry)
            if (doc.role == "amendment" or doc_insts) and any(terms.values()):
                gaps.append("Check the applicability of structured clauses against the amendment chain.")
            if doc.role != "amendment" and not doc_insts:
                for item in terms["checklist"]:
                    label = item["label"]
                    key = _checklist_item_key(doc.document_id, label)
                    if key not in seen_checklist_keys:
                        seen_checklist_keys.add(key)
                        checklist_specs.append({"item_key": key, "label": label, "evidence_ref": {
                            **item["source"], "document_name": doc.display_name,
                            "applicability": item["applicability"], "sources": item["sources"]}})
            for entry in terms["exemptions"]:
                for scope in entry["requirements"]:
                    if exemption_status(
                        structured["exemptions"], entry["beneficiary"], scope
                    ) in {"ambiguous", "conflict"}:
                        gaps.append(
                            f"Conflicting or unverified {scope} exemption terms require review."
                        )
            gaps = list(dict.fromkeys(gaps))
            review_notes.extend(f"[{doc.display_name}] {gap}" for gap in gaps)
            mixed = bool(notices and any(e["source"].get("page") not in notices
                         and e["field"] in {"annual_turnover", "experience_window_years", "emd_amount"}
                         for e in doc_ev_tagged))
            if (doc.role != "amendment" and not doc_insts) or mixed:
                scalar_ev = [e for e in doc_ev_tagged if e.get("field") != "document"
                             and (not doc_insts or e["source"].get("page") not in notices)]
                if scalar_ev:
                    cands = candidates_from_evidence(scalar_ev, doc.document_id)
                    for c, ev_item in zip(cands, scalar_ev):
                        c.evidence_ids = [ev_item["evidence_id"]]
                    all_candidates.extend(cands)

            for note in extracted.get("review_notes", []):
                prefixed = f"[{doc.display_name}] {note}"
                if prefixed not in review_notes:
                    review_notes.append(prefixed)

            analyzed_count += 1
            total_doc_items = sum(len(terms[k]) for k in ("eligibility_requirements", "exemptions", "checklist")) + len(doc_ev_tagged) + len(doc_boq) + len(doc_insts)
            if total_doc_items == 0:
                empty_evidence_count += 1
                doc_status = "no_evidence"
            elif unreadable_pages or gaps:
                doc_status = "partial"
            else:
                doc_status = "analyzed"

            doc_outcomes.append({
                "document_id": doc.document_id,
                "display_name": doc.display_name,
                "role": doc.role,
                "status": doc_status,
                "structured_count": sum(len(terms[k]) for k in ("eligibility_requirements", "exemptions", "checklist")),
                "notice_pages": notices,
                "mixed_notice_and_conditions": mixed,
                "extraction_gaps": gaps,
                "stage": "evidence_extraction",
                "duration_ms": int((time.monotonic() - t0) * 1000),
                "extracted_evidence_count": len(doc_ev_tagged),
                "extracted_boq_count": len(doc_boq),
                "extracted_instruction_count": len(doc_insts),
                "unreadable_pages": unreadable_pages,
                "error": None,
            })
        except PermanentRunError:
            raise
        except Exception as exc:
            failed_count += 1
            corr_id = uuid.uuid4().hex[:8]
            logger.warning("Quick review failed [%s] for doc %s (%s): %s", corr_id, doc.document_id, doc.display_name, exc)
            doc_outcomes.append({
                "document_id": doc.document_id,
                "display_name": doc.display_name,
                "role": doc.role,
                "status": "failed",
                "stage": "ingestion",
                "duration_ms": int((time.monotonic() - t0) * 1000),
                "extracted_evidence_count": 0,
                "extracted_boq_count": 0,
                "error": _sanitize_error_message(str(exc), correlation_id=corr_id),
            })

        if _is_cancelled_or_stale(snapshot.run_id, attempt_token):
            raise RunCancelledError("Run cancelled after document processing.")

    if analyzed_count == 0:
        reasons = "; ".join(
            f"{d['display_name']}: {d['error']}" for d in doc_outcomes if d.get("error")
        ) or "No supported documents could be analyzed."
        raise PermanentRunError("NO_ANALYZED_DOCUMENTS", reasons)

    report, specs = _assemble_package_report(
        snapshot=snapshot,
        mode="quick",
        included_docs=included_docs,
        all_evidence=all_evidence,
        all_candidates=all_candidates,
        all_instructions=all_instructions,
        all_boq_items=all_boq_items,
        all_specs=[],
        all_locations=[],
        all_red_flags=[],
        scope_summaries=[],
        checklist_specs=checklist_specs,
        doc_outcomes=doc_outcomes,
        review_notes=review_notes,
        ocr_gaps=ocr_gaps,
        analyzed_count=analyzed_count,
        empty_evidence_count=empty_evidence_count,
        unsupported_count=unsupported_count,
        failed_count=failed_count,
    )
    if any(d.get("extracted_instruction_count") for d in doc_outcomes):
        for row in structured["eligibility_requirements"] + structured["exemptions"]:
            row["verification_status"] = "review_required"
    report.update(structured)
    _synchronize_exemption_summaries(report)
    return report, specs


def _run_full_pipeline_package(
    snapshot: RunInputSnapshot,
    attempt_token: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute Full AI analysis across all included eligible documents using shared assembly."""
    from ingestion.package_adapter import extract_document_package_data
    from tender_extraction.amendment_extractor import extract_amendments_for_document
    from tender_extraction.reconciliation import Candidate, candidates_from_evidence

    included_docs = [d for d in snapshot.documents if d.included]
    if not included_docs:
        raise PermanentRunError("NO_INCLUDED_DOCUMENTS", "Package has no included documents.")

    all_evidence: list[dict[str, Any]] = []
    all_specs: list[dict[str, Any]] = []
    all_boq_items: list[dict[str, Any]] = []
    all_locations: list[dict[str, Any]] = []
    all_red_flags: list[dict[str, Any]] = []
    all_candidates: list[Candidate] = []
    all_instructions: list[Any] = []
    checklist_specs: list[dict[str, Any]] = []
    seen_checklist_keys: set[str] = set()
    doc_outcomes: list[dict[str, Any]] = []
    review_notes: list[str] = []
    scope_summaries: list[str] = []
    structured = {"eligibility_requirements": [], "exemptions": [], "document_requirements": []}
    ocr_gaps = []
    merged_model_sections: dict[str, dict[str, Any]] = {}

    analyzed_count = 0
    empty_evidence_count = 0
    failed_count = 0
    unsupported_count = 0
    total_docs = len(included_docs)

    for idx, doc in enumerate(included_docs):
        if _is_cancelled_or_stale(snapshot.run_id, attempt_token):
            raise RunCancelledError("Run cancelled before document processing.")

        suffix = Path(doc.display_name).suffix.lower()
        t0 = time.monotonic()

        if suffix not in ANALYZABLE_SUFFIXES:
            unsupported_count += 1
            doc_outcomes.append({
                "document_id": doc.document_id,
                "display_name": doc.display_name,
                "role": doc.role,
                "status": "unsupported",
                "stage": "preflight",
                "duration_ms": int((time.monotonic() - t0) * 1000),
                "extracted_evidence_count": 0,
                "error": f"Unsupported format '{suffix or 'unknown'}'.",
            })
            continue

        file_path = _resolve_upload_path(doc.storage_key)
        if not file_path.is_file():
            raise PermanentRunError("INPUT_MISSING", f"Stored file for '{doc.display_name}' is missing.")
        if _sha256_of_file(file_path) != doc.sha256:
            raise PermanentRunError("INPUT_HASH_MISMATCH", f"Stored file for '{doc.display_name}' failed SHA-256 check.")

        try:
            doc_insts = extract_amendments_for_document(
                file_path,
                document_id=doc.document_id,
                display_name=doc.display_name,
                role=doc.role,
            )
            all_instructions.extend(doc_insts)

            if suffix in {".xlsx", ".xls", ".csv"}:
                _update_progress_guarded(
                    snapshot.run_id, attempt_token,
                    10 + int((idx / max(total_docs, 1)) * 80),
                    f"Extracting workbook {doc.display_name} ({idx + 1}/{total_docs})…",
                )
                extracted = extract_document_package_data(
                    file_path, document_id=doc.document_id, display_name=doc.display_name
                )
                doc_ev = []
                for ev_idx, ev in enumerate(extracted.get("evidence", [])):
                    ev_c = dict(ev)
                    ev_c["evidence_id"] = f"{doc.document_id}:ev:{ev_idx}"
                    ev_c["document_id"] = doc.document_id
                    ev_c["document_name"] = doc.display_name
                    doc_ev.append(ev_c)
                    all_evidence.append(ev_c)
                if doc.role != "amendment" and not doc_insts:
                    scalar_ev = [e for e in doc_ev if e.get("field") != "document"]
                    if scalar_ev:
                        cands = candidates_from_evidence(scalar_ev, doc.document_id)
                        for c, ev_item in zip(cands, scalar_ev):
                            c.evidence_ids = [ev_item["evidence_id"]]
                        all_candidates.extend(cands)
                all_boq_items.extend(extracted.get("boq_items", []))
                for note in extracted.get("review_notes", []):
                    review_notes.append(f"[{doc.display_name}] {note}")
                analyzed_count += 1
                total_items = len(doc_ev) + len(extracted.get("boq_items", []))
                if total_items == 0:
                    empty_evidence_count += 1
                doc_outcomes.append({
                    "document_id": doc.document_id,
                    "display_name": doc.display_name,
                    "role": doc.role,
                    "status": "analyzed" if total_items > 0 else "no_evidence",
                    "stage": "spreadsheet_adapter",
                    "duration_ms": int((time.monotonic() - t0) * 1000),
                    "extracted_evidence_count": len(doc_ev),
                    "extracted_boq_count": len(extracted.get("boq_items", [])),
                    "error": None,
                })
            else:
                def _progress_cb(pct: int, msg: str, _i=idx) -> None:
                    base = int((_i / max(total_docs, 1)) * 85)
                    scaled = base + int((pct / 100.0) * (85 / max(total_docs, 1)))
                    _update_progress_guarded(
                        snapshot.run_id, attempt_token, scaled, f"[{doc.display_name}] {msg}"
                    )

                pipeline = None
                fallback = False
                gaps = []
                try:
                    from tender_extraction.main import TenderExtractionPipeline
                    pipeline = TenderExtractionPipeline(
                        job_id=f"{snapshot.run_id}_{doc.document_id[:8]}", persist_dir=":memory:"
                    )
                    res = pipeline.run(str(file_path), output_path=None, progress_callback=_progress_cb)
                except (ImportError, RuntimeError, OSError) as exc:
                    if isinstance(exc, (PermanentRunError, RunCancelledError)):
                        raise
                    reason = str(exc).lower()
                    known = isinstance(exc, ImportError) or any(k in reason for k in (
                        "model.safetensors", "pytorch_model.bin", "llm model not found",
                        "local gpu inference is unavailable", "failed to load model",
                        "failed to load shared library", "ai procurement generation timed out",
                    ))
                    if suffix != ".pdf" or not known:
                        raise
                    if _is_cancelled_or_stale(snapshot.run_id, attempt_token):
                        raise RunCancelledError("Run cancelled before PDF recovery.")
                    logger.warning("AI unavailable for %s. Recovering PDF evidence: %s", doc.display_name, exc)
                    fallback = True
                    if isinstance(exc, TimeoutError):
                        hint = "AI procurement generation timed out. Check LLM_TIMEOUT_SECONDS or use a faster runtime."
                    elif "llm model not found" in reason:
                        hint = "Local GGUF model missing. Check LLM_MODEL_PATH in .env."
                    elif "local gpu inference is unavailable" in reason:
                        hint = "GPU inference unavailable. Select Local CPU or install CUDA-enabled llama-cpp-python."
                    elif isinstance(exc, ImportError):
                        hint = "Full AI dependency unavailable. Check the Full AI setup in SETUP.md."
                    else:
                        hint = "Model weights unavailable. Check the model files and cache."
                    gaps.append(f"{hint} Showing Quick review evidence only.")
                    res = extract_document_package_data(
                        file_path, document_id=doc.document_id, display_name=doc.display_name,
                        ingested_pages=getattr(pipeline, "ingested_pages", None),
                    )
                    if res.get("unreadable_pages"):
                        ocr_gaps.append({"document_id": doc.document_id, "display_name": doc.display_name,
                                         "pages": res["unreadable_pages"], "message": "Some PDF pages were unreadable."})

                pages = getattr(pipeline, "ingested_pages", None)
                if fallback and not pages:
                    pages = [{"page": b["locator"]["page"], "text": b["raw_text"], "is_ocr": b["ocr"]}
                             for b in res["blocks"] if b["kind"] == "pdf"]
                if suffix == ".pdf" and pages:
                    from tender_extraction.eligibility import extract_structured_requirements
                    terms = extract_structured_requirements(pages, document_id=doc.document_id)
                    if "similar_work" in res.get("selected_clauses", {}):
                        groups = [g for g in terms["eligibility_requirements"]
                                  if g["category"] == "similar_work" and g.get("applicability") != "ambiguous"]
                        if groups:
                            criteria = res.get("eligibility_criteria") or {}
                            criteria["similar_work_criteria"] = [g["source"]["exact_text"] for g in groups]
                            criteria.setdefault("source", groups[0]["source"])
                            res["eligibility_criteria"] = criteria
                    gaps.extend(terms["review_notes"])
                    gaps.extend(_flag_unverified_terms(terms))
                    for group in structured:
                        for term in terms["checklist" if group == "document_requirements" else group]:
                            term.update(document_id=doc.document_id, document_name=doc.display_name)
                            if doc_insts or doc.role == "amendment":
                                term["verification_status"] = "review_required"
                            structured[group].append(term)
                    if doc.role != "amendment" and not doc_insts:
                        for item in terms["checklist"]:
                            key = _checklist_item_key(doc.document_id, item["label"])
                            if key not in seen_checklist_keys:
                                seen_checklist_keys.add(key)
                                checklist_specs.append({"item_key": key, "label": item["label"],
                                    "evidence_ref": {**item["source"], "document_name": doc.display_name,
                                                     "applicability": item["applicability"]}})
                if res.get("incomplete_ai_sections"):
                    gaps.append("Some AI sections could not be verified. Review the source PDF.")
                for note in dict.fromkeys([*gaps, *res.get("review_notes", [])]):
                    review_notes.append(f"[{doc.display_name}] {note}")

                if _is_cancelled_or_stale(snapshot.run_id, attempt_token):
                    raise RunCancelledError("Run cancelled after pipeline execution.")

                for sec_name in ("metadata", "emd_and_exemptions", "eligibility_criteria"):
                    sec_val = res.get(sec_name)
                    if isinstance(sec_val, dict):
                        tgt = merged_model_sections.setdefault(sec_name, {})
                        for k, v in sec_val.items():
                            if k not in tgt and v is not None:
                                tgt[k] = v

                doc_ev = []
                for ev_idx, ev in enumerate(res.get("evidence", [])):
                    ev_c = dict(ev)
                    ev_c["evidence_id"] = f"{doc.document_id}:ev:{ev_idx}"
                    ev_c["document_id"] = doc.document_id
                    ev_c["document_name"] = doc.display_name
                    src = dict(ev_c.get("source") or {})
                    src["document_id"] = doc.document_id
                    src["document_name"] = doc.display_name
                    ev_c["source"] = src
                    doc_ev.append(ev_c)
                    all_evidence.append(ev_c)

                    if ev_c.get("field") == "document":
                        item_key = _checklist_item_key(doc.document_id, str(ev_c.get("value", "")))
                        if item_key not in seen_checklist_keys:
                            seen_checklist_keys.add(item_key)
                            checklist_specs.append({
                                "item_key": item_key,
                                "label": str(ev_c.get("value", "")),
                                "evidence_ref": {
                                    "evidence_id": ev_c["evidence_id"],
                                    "document_id": doc.document_id,
                                    "document_name": doc.display_name,
                                    "page": src.get("page"),
                                    "exact_text": src.get("exact_text"),
                                },
                            })

                for sp in res.get("technical_specifications", []):
                    sp_c = dict(sp)
                    sp_c["document_id"] = doc.document_id
                    sp_c["document_name"] = doc.display_name
                    all_specs.append(sp_c)
                for boq in res.get("boq_items", []):
                    b_c = dict(boq)
                    b_c["document_id"] = doc.document_id
                    b_c["document_name"] = doc.display_name
                    all_boq_items.append(b_c)
                for loc in res.get("delivery_locations", []):
                    l_c = dict(loc)
                    l_c["document_id"] = doc.document_id
                    l_c["document_name"] = doc.display_name
                    all_locations.append(l_c)
                for rf in res.get("compliance_red_flags", []):
                    r_c = dict(rf)
                    r_c["document_id"] = doc.document_id
                    r_c["document_name"] = doc.display_name
                    all_red_flags.append(r_c)

                scope = res.get("scope_of_work") or {}
                if scope.get("summary") and scope.get("summary") != "NOT_FOUND":
                    scope_summaries.append(f"[{doc.display_name}] {scope['summary']}")

                if doc.role != "amendment" and not doc_insts:
                    scalar_ev = [e for e in doc_ev if e.get("field") != "document"]
                    if scalar_ev:
                        cands = candidates_from_evidence(scalar_ev, doc.document_id)
                        for c, ev_item in zip(cands, scalar_ev):
                            c.evidence_ids = [ev_item["evidence_id"]]
                        all_candidates.extend(cands)

                analyzed_count += 1
                total_items = len(doc_ev) + len(res.get("boq_items", [])) + len(doc_insts)
                if total_items == 0:
                    empty_evidence_count += 1
                doc_outcomes.append({
                    "document_id": doc.document_id,
                    "display_name": doc.display_name,
                    "role": doc.role,
                    "status": "analyzed" if total_items > 0 else "no_evidence",
                    "stage": "quick_fallback" if fallback else "full_pipeline",
                    "selected_clauses": res.get("selected_clauses", {}),
                    "stage_latencies_seconds": res.get("stage_latencies_seconds"),
                    "inference_plan": res.get("inference_plan"),
                    "llm_telemetry": res.get("llm_telemetry"),
                    "extraction_gaps": gaps,
                    "duration_ms": int((time.monotonic() - t0) * 1000),
                    "extracted_evidence_count": len(doc_ev),
                    "extracted_instruction_count": len(doc_insts),
                    "error": None,
                })
        except PermanentRunError:
            raise
        except RunCancelledError:
            raise
        except Exception as exc:
            failed_count += 1
            corr_id = uuid.uuid4().hex[:8]
            logger.warning("Full pipeline failed [%s] for %s: %s", corr_id, doc.display_name, exc)
            doc_outcomes.append({
                "document_id": doc.document_id,
                "display_name": doc.display_name,
                "role": doc.role,
                "status": "failed",
                "stage": "full_pipeline",
                "duration_ms": int((time.monotonic() - t0) * 1000),
                "extracted_evidence_count": 0,
                "error": _sanitize_error_message(str(exc), correlation_id=corr_id),
            })

    if analyzed_count == 0:
        raise PermanentRunError("NO_ANALYZED_DOCUMENTS", "No included documents succeeded in Full AI analysis.")

    report, specs = _assemble_package_report(
        snapshot=snapshot,
        mode="full",
        included_docs=included_docs,
        all_evidence=all_evidence,
        all_candidates=all_candidates,
        all_instructions=all_instructions,
        all_boq_items=all_boq_items,
        all_specs=all_specs,
        all_locations=all_locations,
        all_red_flags=all_red_flags,
        scope_summaries=scope_summaries,
        checklist_specs=checklist_specs,
        doc_outcomes=doc_outcomes,
        review_notes=review_notes,
        ocr_gaps=ocr_gaps,
        analyzed_count=analyzed_count,
        empty_evidence_count=empty_evidence_count,
        unsupported_count=unsupported_count,
        failed_count=failed_count,
        model_sections=merged_model_sections,
    )
    report.update(structured)
    _synchronize_exemption_summaries(report)
    return report, specs


def _cleanup_temp_files(run_id: str) -> None:
    try:
        for p in OUTPUT_DIR.glob(f".tmp-{run_id}-*"):
            p.unlink(missing_ok=True)
    except OSError:
        pass


def _publish_result_atomically(
    snapshot: RunInputSnapshot,
    attempt_token: str,
    result: dict[str, Any],
    checklist_specs: list[dict[str, Any]],
) -> None:
    """Write, validate, fsync, atomically replace, and publish in one guarded transaction."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = OUTPUT_DIR / f".tmp-{snapshot.run_id}-{attempt_token}.json"
    final_path = OUTPUT_DIR / f"{snapshot.run_id}-{attempt_token}.json"

    payload = json.dumps(result, ensure_ascii=False, indent=2)
    # Validate JSON before publishing
    json.loads(payload)

    with tmp_path.open("w", encoding="utf-8") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())

    tmp_path.replace(final_path)

    # Final cancellation / ownership check + atomic DB publication
    published = False
    try:
        with session_scope() as session:
            if not RunRepo.is_owned_running(session, snapshot.run_id, attempt_token):
                raise RunCancelledError("Run was cancelled or superseded before publication.")

            # Checklist carry-forward from previous run when (item_key, label) is unchanged
            pkg_row = PackageRepo.get(session, snapshot.package_id)
            prev_items: dict[str, Any] = {}
            if pkg_row and pkg_row.latest_run_id and pkg_row.latest_run_id != snapshot.run_id:
                for p_it in ChecklistRepo.list_for_run(session, snapshot.package_id, pkg_row.latest_run_id):
                    prev_items[p_it.item_key] = p_it

            for spec in checklist_specs:
                prev = prev_items.get(spec["item_key"])
                carried_done = bool(
                    prev is not None
                    and prev.completed
                    and prev.label == spec["label"]
                )
                ChecklistRepo.upsert(
                    session,
                    package_id=snapshot.package_id,
                    run_id=snapshot.run_id,
                    item_key=spec["item_key"],
                    label=spec["label"],
                    completed=carried_done,
                    notes=prev.notes if carried_done else None,
                    evidence_ref=spec.get("evidence_ref"),
                )

            ok = RunRepo.complete(
                session,
                snapshot.run_id,
                result_path=str(final_path),
                attempt_token=attempt_token,
            )
            if not ok:
                raise RunCancelledError("Run completion rejected because ownership was lost.")

            PackageRepo.update_latest_run(session, snapshot.package_id, snapshot.run_id)
            session.commit()
            published = True
    finally:
        if not published:
            final_path.unlink(missing_ok=True)
        _cleanup_temp_files(snapshot.run_id)


def _execute_run(snapshot: RunInputSnapshot, attempt_token: str) -> None:
    """Execute one claimed run with background heartbeat, cancellation checks, and atomic publish."""
    stop_hb = threading.Event()

    def _heartbeat_loop() -> None:
        while not stop_hb.wait(timeout=HEARTBEAT_INTERVAL_SECONDS):
            try:
                with session_scope() as session:
                    ok = RunRepo.heartbeat(
                        session,
                        snapshot.run_id,
                        attempt_token=attempt_token,
                        lease_seconds=LEASE_SECONDS,
                    )
                    session.commit()
                if not ok:
                    return
            except Exception:
                logger.warning("Heartbeat failed for run %s", snapshot.run_id, exc_info=True)

    hb_thread = threading.Thread(
        target=_heartbeat_loop,
        daemon=True,
        name=f"tenderaudit-hb-{snapshot.run_id[:8]}",
    )
    hb_thread.start()

    try:
        if _is_cancelled_or_stale(snapshot.run_id, attempt_token):
            raise RunCancelledError("Run cancelled before start.")

        if snapshot.mode == "quick":
            result, checklist_specs = _run_quick_review_package(snapshot, attempt_token)
        else:
            result, checklist_specs = _run_full_pipeline_package(snapshot, attempt_token)

        _publish_result_atomically(snapshot, attempt_token, result, checklist_specs)

    except RunCancelledError:
        logger.info("Run %s stopped cleanly due to cancellation or lease loss.", snapshot.run_id)
        _cleanup_temp_files(snapshot.run_id)
    except PermanentRunError as exc:
        logger.warning("Run %s failed permanently (%s): %s", snapshot.run_id, exc.code, exc)
        _cleanup_temp_files(snapshot.run_id)
        with session_scope() as session:
            RunRepo.fail(
                session,
                snapshot.run_id,
                str(exc),
                error_code=exc.code,
                attempt_token=attempt_token,
            )
            session.commit()
    except Exception as exc:
        logger.error("Run %s failed unexpectedly: %s", snapshot.run_id, exc, exc_info=True)
        _cleanup_temp_files(snapshot.run_id)
        with session_scope() as session:
            RunRepo.fail(
                session,
                snapshot.run_id,
                "Analysis failed due to an unexpected internal error.",
                error_code="INTERNAL_ERROR",
                attempt_token=attempt_token,
            )
            session.commit()
    finally:
        stop_hb.set()
        hb_thread.join(timeout=1.0)


# ---------------------------------------------------------------------------
# Package CRUD
# ---------------------------------------------------------------------------

@router.post("", status_code=201)
def create_tender(body: CreateTenderRequest):
    """Create a new empty tender package."""
    try:
        lang = validate_language(body.language)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    with session_scope() as session:
        pkg = PackageRepo.create(
            session,
            title=body.title,
            bid_reference=body.bid_reference,
            language=lang,
            default_mode=body.default_mode,
        )
        session.commit()
        session.refresh(pkg)
        return _pkg_summary(pkg, session)


@router.get("")
def list_tenders():
    """List all tender packages, newest first."""
    with session_scope() as session:
        packages = PackageRepo.list_all(session)
        return [_pkg_summary(p, session) for p in packages]


@router.get("/{package_id}")
def get_tender(package_id: str):
    with session_scope() as session:
        pkg = _require_package(session, package_id)
        return _pkg_summary(pkg, session)


@router.patch("/{package_id}")
def update_tender(package_id: str, body: PatchTenderRequest):
    with session_scope() as session:
        pkg = _require_package(session, package_id)
        if body.title is not None:
            pkg.title = body.title
        if body.bid_reference is not None:
            pkg.bid_reference = body.bid_reference
        if body.language is not None:
            try:
                pkg.language = validate_language(body.language)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc))
        if body.default_mode is not None:
            pkg.default_mode = body.default_mode
        pkg.updated_at = _now_utc()
        session.commit()
        session.refresh(pkg)
        return _pkg_summary(pkg, session)


@router.delete("/{package_id}", status_code=204)
def delete_tender(package_id: str):
    """Delete a package and all its runs and documents."""
    with session_scope() as session:
        ok = PackageRepo.delete(session, package_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Tender package not found.")
        session.commit()


# ---------------------------------------------------------------------------
# Document upload and manifest
# ---------------------------------------------------------------------------

@router.post("/{package_id}/documents", status_code=202)
async def add_document(
    package_id: str,
    file: UploadFile = File(...),
    relative_path: Optional[str] = Form(default=None),
    role: Optional[str] = Form(default=None),
):
    """Upload a file (or ZIP archive) and attach it to this tender package."""
    from ingestion.classifier import classify_role
    from ingestion.package_adapter import extract_primary_bid_id, verify_file_content
    from ingestion.safe_zip import expand_zip

    with session_scope() as session:
        pkg = _require_package(session, package_id)
        pkg_bid_ref = pkg.bid_reference

    norm_role: Optional[str] = None
    if role is not None and role.strip():
        norm_role = role.strip()
        if norm_role not in SUPPORTED_ROLES:
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported document role '{norm_role}'. Supported: {', '.join(sorted(SUPPORTED_ROLES))}",
            )

    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail=(
                f"'{suffix}' files are not supported. "
                + ("Binary .doc files must be converted to .docx."
                   if suffix == ".doc" else
                   f"Supported formats: {', '.join(sorted(SUPPORTED_SUFFIXES))}")
            ),
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    stage_tmp = UPLOAD_DIR / f".stage-{uuid.uuid4().hex}{suffix}"
    hasher = hashlib.sha256()
    byte_count = 0

    try:
        with stage_tmp.open("wb") as out_f:
            while True:
                chunk = await file.read(64 * 1024)
                if not chunk:
                    break
                byte_count += len(chunk)
                if byte_count > _MAX_FILE_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds the {_MAX_FILE_BYTES // (1024*1024)} MiB per-file limit.",
                    )
                hasher.update(chunk)
                out_f.write(chunk)

        if byte_count == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        content_err = verify_file_content(stage_tmp, suffix)
        if content_err is not None:
            raise HTTPException(status_code=415, detail=content_err)

        sha256 = hasher.hexdigest()
        display_name = Path(file.filename or "document").name[:200]

        def _attach_one(
            src_path: Path,
            m_display: str,
            m_suffix: str,
            m_sha256: str,
            m_bytes: int,
            m_rel_path: Optional[str],
            m_lineage: Optional[list[str]],
            explicit_role: Optional[str] = None,
        ) -> dict[str, Any]:
            storage_key = _safe_storage_key(m_sha256[:16], m_display)
            dest = UPLOAD_DIR / storage_key
            if not dest.exists():
                tmp_dest = dest.with_name(f".tmp-{uuid.uuid4().hex}{dest.suffix}")
                shutil.copyfile(src_path, tmp_dest)
                tmp_dest.replace(dest)

            text_sample = ""
            if m_suffix == ".pdf":
                try:
                    import fitz
                    with fitz.open(str(dest)) as pdf_doc:
                        text_sample = pdf_doc[0].get_text()[:2000] if pdf_doc.page_count > 0 else ""
                except Exception:
                    pass
            cls = classify_role(display_name=m_display, text_sample=text_sample)
            if explicit_role and explicit_role != "unknown":
                assigned_role = explicit_role
                assigned_role_source = "user"
            else:
                assigned_role = cls["role"]
                assigned_role_source = "auto"
            found_bid = extract_primary_bid_id(dest, m_suffix)

            with session_scope() as session:
                pkg_row = _require_package(session, package_id)
                existing_docs = DocumentRepo.list_documents(session, package_id)
                total_pkg_bytes = sum(
                    d.stored_file.byte_count for d in existing_docs if d.stored_file
                )
                if total_pkg_bytes + m_bytes > _MAX_PKG_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"Package total exceeds the {_MAX_PKG_BYTES // (1024*1024)} MiB limit. "
                            "Remove some documents or create a new package."
                        ),
                    )

                sf = DocumentRepo.get_or_create_stored_file(
                    session,
                    storage_key=storage_key,
                    sha256=m_sha256,
                    byte_count=m_bytes,
                    media_type=_media_type(m_suffix),
                )
                session.flush()

                existing_doc = next(
                    (d for d in existing_docs if d.stored_file and d.stored_file.sha256 == m_sha256),
                    None,
                )
                if existing_doc is not None:
                    # Record alias on existing document
                    warns = json.loads(existing_doc.identity_warnings) if existing_doc.identity_warnings else []
                    alias_tag = f"alias:{m_display}"
                    if m_display != existing_doc.display_name and alias_tag not in warns:
                        warns.append(alias_tag)
                        existing_doc.identity_warnings = json.dumps(warns)
                        session.commit()
                    return {
                        "status": "duplicate",
                        "document_id": existing_doc.id,
                        "display_name": m_display,
                        "duplicate_of": existing_doc.display_name,
                        "sha256": m_sha256,
                        "archive_lineage": m_lineage,
                        "reason": (
                            f"This file has identical content to "
                            f"'{existing_doc.display_name}' already in this package. "
                            "A duplicate does not count as independent evidence."
                        ),
                    }

                # Identity protection: quarantine foreign tender IDs
                id_warnings = list(cls.get("warnings", []))
                included = True
                anchor_bid = pkg_row.bid_reference
                if not anchor_bid:
                    for d in existing_docs:
                        if d.included and d.role == "main_bid":
                            # Check stored main bid ID
                            w_list = json.loads(d.identity_warnings) if d.identity_warnings else []
                            for w in w_list:
                                if w.startswith("bid_id:"):
                                    anchor_bid = w.split(":", 1)[1]
                                    break
                        if anchor_bid:
                            break

                if found_bid:
                    if not anchor_bid and assigned_role == "main_bid":
                        pkg_row.bid_reference = found_bid
                        id_warnings.append(f"bid_id:{found_bid}")
                    elif anchor_bid and found_bid != anchor_bid and assigned_role != "amendment":
                        included = False
                        id_warnings.append(f"foreign_tender_id:{found_bid}")

                doc = DocumentRepo.add_document(
                    session,
                    package_id=package_id,
                    stored_file=sf,
                    display_name=m_display,
                    role=assigned_role,
                    role_source=assigned_role_source,
                    relative_path=m_rel_path,
                    archive_lineage=m_lineage,
                )
                doc.included = included
                if id_warnings:
                    doc.identity_warnings = json.dumps(id_warnings)
                session.commit()
                session.refresh(doc)

                return {
                    "status": "accepted" if included else "quarantined",
                    "document_id": doc.id,
                    "package_id": package_id,
                    "display_name": m_display,
                    "relative_path": m_rel_path,
                    "archive_lineage": m_lineage,
                    "sha256": m_sha256,
                    "byte_count": m_bytes,
                    "role": assigned_role,
                    "role_source": assigned_role_source,
                    "role_confidence": 1.0 if assigned_role_source == "user" else cls["confidence"],
                    "role_reasons": (
                        ["Explicitly selected by user"] if assigned_role_source == "user" else cls["reasons"]
                    ),
                    "warnings": id_warnings,
                    "included": included,
                }

        # ZIP expansion path (4.2B / 4.2C)
        if suffix == ".zip":
            stage_zip_dir = UPLOAD_DIR / f".zipstage-{uuid.uuid4().hex}"
            try:
                with stage_tmp.open("rb") as zf_stream:
                    exp = expand_zip(zf_stream, output_dir=stage_zip_dir, display_name=display_name)
                if exp.get("error"):
                    raise HTTPException(status_code=400, detail=exp["error"])

                member_results: list[dict[str, Any]] = []
                totals = {"accepted": 0, "duplicate": 0, "unsupported": 0, "quarantined": 0}
                for m in exp.get("members", []):
                    m_status = m.get("status")
                    if m_status != "accepted":
                        totals[m_status if m_status in totals else "quarantined"] += 1
                        member_results.append({
                            "display_name": m.get("display_name"),
                            "original_name": m.get("original_name"),
                            "archive_lineage": m.get("archive_lineage"),
                            "status": m_status,
                            "reason": m.get("reason"),
                            "sha256": m.get("sha256"),
                            "byte_count": m.get("byte_count", 0),
                            "included": False,
                        })
                        continue

                    m_path = stage_zip_dir.parent / m["storage_key"]
                    m_suffix = Path(m["display_name"]).suffix.lower()
                    m_err = verify_file_content(m_path, m_suffix)
                    if m_err is not None:
                        totals["quarantined"] += 1
                        member_results.append({
                            "display_name": m["display_name"],
                            "original_name": m.get("original_name"),
                            "archive_lineage": m.get("archive_lineage"),
                            "status": "quarantined",
                            "reason": m_err,
                            "sha256": m.get("sha256"),
                            "byte_count": m.get("byte_count", 0),
                            "included": False,
                        })
                        continue

                    res_entry = _attach_one(
                        m_path,
                        m["display_name"],
                        m_suffix,
                        m["sha256"],
                        m["byte_count"],
                        m.get("original_name"),
                        m.get("archive_lineage"),
                    )
                    st_key = res_entry["status"]
                    totals[st_key if st_key in totals else "accepted"] += 1
                    member_results.append(res_entry)

                # Persist omitted/unsupported/duplicate/quarantined archive outcomes (4.3A)
                omitted = [m for m in member_results if m.get("status") != "accepted"]
                if omitted:
                    with session_scope() as session:
                        PackageRepo.append_archive_outcomes(session, package_id, omitted)
                        session.commit()

                return {
                    "schema_version": 2,
                    "status": "expanded",
                    "package_id": package_id,
                    "archive_name": display_name,
                    "members": member_results,
                    "totals": totals,
                    "total_expanded_bytes": exp.get("total_expanded_bytes", 0),
                }
            finally:
                shutil.rmtree(stage_zip_dir, ignore_errors=True)

        # Direct single-file path
        return _attach_one(stage_tmp, display_name, suffix, sha256, byte_count, relative_path, None, norm_role)
    finally:
        stage_tmp.unlink(missing_ok=True)


@router.get("/{package_id}/documents")
def get_manifest(package_id: str):
    """Return the manifest of all documents in this package."""
    with session_scope() as session:
        _require_package(session, package_id)
        docs = DocumentRepo.list_documents(session, package_id)
        return [
            {
                "document_id": d.id,
                "display_name": d.display_name,
                "role": d.role,
                "role_source": d.role_source,
                "included": d.included,
                "sha256": d.stored_file.sha256 if d.stored_file else None,
                "byte_count": d.stored_file.byte_count if d.stored_file else None,
                "media_type": d.stored_file.media_type if d.stored_file else None,
                "archive_lineage": json.loads(d.archive_lineage) if d.archive_lineage else None,
                "identity_warnings": json.loads(d.identity_warnings) if d.identity_warnings else [],
                "created_at": d.created_at,
            }
            for d in docs
        ]


@router.patch("/{package_id}/documents/{doc_id}")
def update_document(package_id: str, doc_id: str, body: PatchDocumentRequest):
    """Update a document's role or inclusion status."""
    if body.role is not None and body.role not in SUPPORTED_ROLES:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported document role '{body.role}'. Supported: {', '.join(sorted(SUPPORTED_ROLES))}",
        )
    with session_scope() as session:
        _require_package(session, package_id)
        _require_document(session, package_id, doc_id)
        if body.role is not None:
            DocumentRepo.update_role(session, doc_id, body.role)
        if body.included is not None:
            DocumentRepo.set_included(session, doc_id, body.included)
        session.commit()
    return {"status": "updated", "document_id": doc_id}


@router.delete("/{package_id}/documents/{doc_id}", status_code=204)
def remove_document(package_id: str, doc_id: str):
    with session_scope() as session:
        _require_package(session, package_id)
        doc = _require_document(session, package_id, doc_id)
        session.delete(doc)
        session.commit()


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

@router.post("/{package_id}/runs", status_code=202)
def start_run(
    package_id: str,
    body: StartRunRequest,
    idempotency_key_header: Optional[str] = Header(default=None, alias="Idempotency-Key"),
):
    """Start a new analysis run for this package, capturing an immutable input snapshot."""
    idem_key = body.idempotency_key or idempotency_key_header

    with session_scope() as session:
        pkg = _require_package(session, package_id)

        lang_input = body.language or pkg.language or "en"
        try:
            lang = validate_language(lang_input)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

        docs = DocumentRepo.list_documents(session, package_id)
        included = [d for d in docs if d.included]
        if not included:
            raise HTTPException(status_code=409, detail="Package has no included documents.")

        manifest, fingerprint = _build_manifest_payload(
            package_id=package_id,
            mode=body.mode,
            language=lang,
            docs=docs,
        )

        if idem_key:
            existing = RunRepo.get_by_idempotency_key(session, package_id, idem_key)
            if existing is not None:
                if (
                    existing.mode != body.mode
                    or existing.language != lang
                    or (existing.manifest_fingerprint or "") != fingerprint
                ):
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            "Idempotency-Key was already used for a different run "
                            "mode, language, or document manifest."
                        ),
                    )
                _wake_worker()
                return {
                    "run_id": existing.id,
                    "status": existing.status,
                    "mode": existing.mode,
                    "idempotent_replay": True,
                }

        existing_runs = RunRepo.list_for_package(session, package_id)
        next_rev = max((getattr(r, "revision_number", 1) for r in existing_runs), default=0) + 1
        run = RunRepo.create(
            session,
            package_id=package_id,
            mode=body.mode,
            input_manifest=manifest,
            manifest_fingerprint=fingerprint,
            idempotency_key=idem_key,
            language=lang,
            parent_run_id=pkg.latest_run_id,
            revision_number=next_rev,
            as_of_date=body.as_of_date,
        )
        session.commit()
        session.refresh(run)
        run_id = run.id

    _wake_worker()
    return {"run_id": run_id, "status": "queued", "mode": body.mode}


@router.get("/{package_id}/runs")
def list_runs(package_id: str):
    with session_scope() as session:
        _require_package(session, package_id)
        runs = RunRepo.list_for_package(session, package_id)
        return [_run_summary(r) for r in runs]


@router.get("/{package_id}/runs/{run_id}")
def get_run(package_id: str, run_id: str):
    with session_scope() as session:
        _require_package(session, package_id)
        run = _require_run(session, package_id, run_id)
        return _run_summary(run)


@router.post("/{package_id}/runs/{run_id}/cancel")
def cancel_run(package_id: str, run_id: str):
    with session_scope() as session:
        _require_package(session, package_id)
        _require_run(session, package_id, run_id)
        ok = RunRepo.cancel(session, run_id)
        session.commit()
    if not ok:
        raise HTTPException(status_code=409, detail="Run cannot be cancelled in its current state.")
    return {"run_id": run_id, "status": "cancelled"}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _serialize_review_event(ev) -> dict[str, Any]:
    return {
        "id": ev.id,
        "package_id": ev.package_id,
        "run_id": ev.run_id,
        "target_key": ev.target_key,
        "action": ev.action,
        "selected_candidate_id": ev.selected_candidate_id,
        "selected_relation_id": ev.selected_relation_id,
        "prior_interpretation": json.loads(ev.prior_interpretation) if ev.prior_interpretation else None,
        "new_interpretation": json.loads(ev.new_interpretation) if ev.new_interpretation else None,
        "rationale": ev.rationale,
        "actor_label": ev.actor_label,
        "base_fingerprint": ev.base_fingerprint,
        "report_revision": ev.report_revision,
        "created_at": ev.created_at,
    }


def _apply_reviews_to_result(
    result: dict[str, Any],
    review_events: list[dict[str, Any]],
    *,
    lot: Optional[str] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], str]:
    """Recompute effective_requirements with persisted ReviewEvents without mutating snapshot."""
    from tender_extraction.amendment_extractor import RevisionInstruction
    from tender_extraction.reconciliation import Candidate, resolve_package

    raw_cands = result.get("candidates")
    raw_insts = result.get("instructions")

    if raw_cands is not None and raw_insts is not None:
        cands = [Candidate(**c) for c in raw_cands]
        insts = [RevisionInstruction(**i) for i in raw_insts]
        resolved = [asdict(r) for r in resolve_package(cands, insts, reviewer_events=review_events)]
    else:
        # Historical Phase 4.1/4.2 report without candidates/instructions arrays
        resolved = list(result.get("effective_requirements") or result.get("resolutions") or [])

    if lot:
        resolved = [r for r in resolved if (r.get("lot") or "").lower() == lot.lower() or r.get("lot") is None]

    conflicts = [
        r for r in resolved
        if r.get("blocking") or r.get("status") in ("CONFLICT", "REVIEW_REQUIRED")
    ]
    blocking_reasons = [
        {
            "code": r.get("reason_code", "CONFLICT"),
            "target_key": r.get("target_key", r.get("field")),
            "field": r.get("field"),
            "lot": r.get("lot") or "",
            "message": r.get("rationale", ""),
        }
        for r in resolved
        if r.get("blocking")
    ]
    # Keep non-requirement blockers (like empty evidence or partial processing)
    for b in result.get("blocking_reasons", []):
        if b.get("target_key") == "package":
            blocking_reasons.append(b)

    if any(r.get("blocking") for r in resolved):
        review_status = "blocked"
    elif result.get("coverage", {}).get("status") != "complete":
        review_status = "review_required"
    else:
        review_status = "ready"

    return resolved, conflicts, blocking_reasons, review_status


@router.get("/{package_id}/runs/{run_id}/report")
def get_report(
    package_id: str,
    run_id: str,
    language: Optional[str] = Query(default=None),
    lot: Optional[str] = Query(default=None),
):
    """Return the consolidated analysis report for a run."""
    with session_scope() as session:
        pkg = _require_package(session, package_id)
        run = _require_run(session, package_id, run_id)

        raw_lang = language if language is not None else (run.language or pkg.language or "en")
        try:
            lang = validate_language(raw_lang)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

        if run.status != "done":
            raise HTTPException(
                status_code=409,
                detail=f"Run is {run.status}; report is only available for completed runs.",
            )
        result_path = run.result_path
        if not result_path or not Path(result_path).is_file():
            raise HTTPException(status_code=404, detail="Run result file not found.")

        items = ChecklistRepo.list_for_run(session, package_id, run_id)
        checklist = [
            {
                "id": it.id,
                "item_key": it.item_key,
                "label": it.label,
                "completed": it.completed,
                "notes": it.notes,
                "evidence_ref": json.loads(it.evidence_ref) if it.evidence_ref else None,
            }
            for it in items
        ]
        events = [_serialize_review_event(e) for e in ReviewRepo.list_for_run(session, package_id, run_id)]
        report_rev = max([e["report_revision"] for e in events], default=1)
        manifest_fp = run.manifest_fingerprint
        run_mode = run.mode
        revision_number = getattr(run, "revision_number", 1)
        parent_run_id = getattr(run, "parent_run_id", None)
        as_of_date = getattr(run, "as_of_date", None)
        archive_outcomes = json.loads(pkg.archive_outcomes) if getattr(pkg, "archive_outcomes", None) else []

    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    effective_reqs, scoped_conflicts, blocking_reasons, review_status = _apply_reviews_to_result(
        result, events, lot=lot
    )

    return {
        "run_id": run_id,
        "package_id": package_id,
        "mode": run_mode,
        "language": lang,
        "lot_filter": lot,
        "schema_version": result.get("schema_version", 1),
        "revision_number": revision_number,
        "report_revision": report_rev,
        "parent_run_id": parent_run_id,
        "as_of_date": as_of_date,
        "manifest_fingerprint": manifest_fp,
        "processing_status": result.get("processing_status", "complete"),
        "extraction_coverage": result.get("extraction_coverage", "has_evidence"),
        "review_status": review_status,
        "blocking_reasons": blocking_reasons,
        "amendment_coverage": result.get("amendment_coverage", {
            "instructions_extracted": 0,
            "applied_count": 0,
            "pending_count": 0,
            "historical_snapshot": True,
        }),
        "archive_outcomes": archive_outcomes,
        "labels": {
            "gate_turnover": t("gate.turnover", lang),
            "gate_experience": t("gate.experience", lang),
            "gate_emd": t("gate.emd", lang),
            "original_excerpt": t("evidence.original_excerpt", lang),
            "translated_explanation": t("evidence.translated_explanation", lang),
            "review_required": t("evidence.review_required", lang),
            "coverage_warning": t("report.coverage_warning", lang),
            "original_clause": t("label.original_clause", lang),
            "revised_clause": t("label.revised_clause", lang),
            "reviewer_interpretation": t("label.reviewer_interpretation", lang),
            "view_source": t("label.view_source", lang),
        },
        "coverage": result.get("coverage"),
        "effective_requirements": effective_reqs,
        "scoped_conflicts": scoped_conflicts,
        "resolutions": effective_reqs,
        "review_events": events,
        "evidence": result.get("evidence", []),
        "eligibility_requirements": result.get("eligibility_requirements", []),
        "exemptions": result.get("exemptions", []),
        "document_requirements": result.get("document_requirements", []),
        "review_notes": result.get("review_notes", []),
        "metadata": result.get("metadata"),
        "emd_and_exemptions": result.get("emd_and_exemptions"),
        "eligibility_criteria": result.get("eligibility_criteria"),
        "technical_specifications": result.get("technical_specifications", []),
        "scope_of_work": result.get("scope_of_work"),
        "boq_items": result.get("boq_items", []),
        "delivery_locations": result.get("delivery_locations", []),
        "compliance_red_flags": result.get("compliance_red_flags", []),
        "checklist": checklist,
    }


@router.get("/{package_id}/runs/{run_id}/changes")
def get_changes(
    package_id: str,
    run_id: str,
    baseline_run_id: Optional[str] = Query(default=None),
):
    """Return chronological amendment changes, additions, deletions, and pending items."""
    with session_scope() as session:
        _require_package(session, package_id)
        run = _require_run(session, package_id, run_id)
        if run.status != "done" or not run.result_path:
            raise HTTPException(status_code=409, detail="Run not complete.")
        result_path = run.result_path
        events = [_serialize_review_event(e) for e in ReviewRepo.list_for_run(session, package_id, run_id)]

        baseline_reqs = None
        if baseline_run_id:
            b_run = _require_run(session, package_id, baseline_run_id)
            if b_run.status == "done" and b_run.result_path and Path(b_run.result_path).is_file():
                b_res = json.loads(Path(b_run.result_path).read_text(encoding="utf-8"))
                baseline_reqs = b_res.get("effective_requirements") or b_res.get("resolutions") or []

    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    effective_reqs, _conflicts, _blocking, _status = _apply_reviews_to_result(result, events)

    additions = [r for r in effective_reqs if r.get("disposition") == "added"]
    replacements = [r for r in effective_reqs if r.get("disposition") == "amended"]
    deletions = [r for r in effective_reqs if r.get("disposition") == "withdrawn"]
    pending = [r for r in effective_reqs if r.get("pending_instruction_ids")]
    unchanged_count = sum(1 for r in effective_reqs if r.get("disposition") in ("unchanged", "corroborated"))

    return {
        "run_id": run_id,
        "package_id": package_id,
        "baseline_run_id": baseline_run_id,
        "additions": additions,
        "replacements": replacements,
        "deletions": deletions,
        "pending_relationships": pending,
        "unchanged_count": unchanged_count,
        "instructions": result.get("instructions", []),
        "baseline_requirements": baseline_reqs,
    }


@router.get("/{package_id}/runs/{run_id}/conflicts")
def get_conflicts(
    package_id: str,
    run_id: str,
    lot: Optional[str] = Query(default=None),
    state: str = Query(default="all", pattern="^(open|resolved|all)$"),
):
    """Return scoped conflicts/disputes for human review."""
    with session_scope() as session:
        _require_package(session, package_id)
        run = _require_run(session, package_id, run_id)
        if run.status != "done" or not run.result_path:
            raise HTTPException(status_code=409, detail="Run not complete.")
        result_path = run.result_path
        events = [_serialize_review_event(e) for e in ReviewRepo.list_for_run(session, package_id, run_id)]
        report_rev = max([e["report_revision"] for e in events], default=1)

    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    effective_reqs, _conflicts, _blocking, _status = _apply_reviews_to_result(result, events, lot=lot)

    # Include any group that has >1 alternative or was disputed/amended/reviewed
    items = []
    for r in effective_reqs:
        is_open = bool(r.get("blocking") or r.get("status") in ("CONFLICT", "REVIEW_REQUIRED"))
        is_reviewed = r.get("disposition") == "reviewer_interpretation"
        if state == "open" and not is_open:
            continue
        if state == "resolved" and (is_open or not is_reviewed):
            continue
        if state == "all" and not (is_open or is_reviewed or len(r.get("alternatives", [])) > 1 or r.get("applied_instruction_ids")):
            continue
        items.append(r)

    return {
        "run_id": run_id,
        "package_id": package_id,
        "report_revision": report_rev,
        "conflicts": items,
    }


@router.post("/{package_id}/runs/{run_id}/reviews", status_code=201)
def post_review_action(
    package_id: str,
    run_id: str,
    body: ReviewActionRequest,
    idempotency_key_header: Optional[str] = Header(default=None, alias="Idempotency-Key"),
):
    """Persist a human review decision or reversal with optimistic revision check."""
    idem_key = body.idempotency_key or idempotency_key_header

    with session_scope() as session:
        _require_package(session, package_id)
        run = _require_run(session, package_id, run_id)
        if run.status != "done" or not run.result_path:
            raise HTTPException(status_code=409, detail="Run is not complete.")

        if idem_key:
            existing = ReviewRepo.get_by_idempotency_key(session, package_id, run_id, idem_key)
            if existing is not None:
                return {
                    "idempotent_replay": True,
                    "event": _serialize_review_event(existing),
                    "report_revision": existing.report_revision,
                }

        current_rev = ReviewRepo.latest_revision_for_run(session, package_id, run_id)
        if body.expected_revision != current_rev:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Stale report revision: expected {body.expected_revision}, "
                    f"current is {current_rev}. Refresh the report and retry."
                ),
            )

        if body.action in ("select_candidate", "provisional_interpretation", "revert") and not (body.rationale or "").strip():
            raise HTTPException(status_code=422, detail="A rationale is required for this review action.")

        result = json.loads(Path(run.result_path).read_text(encoding="utf-8"))
        prior_events = [_serialize_review_event(e) for e in ReviewRepo.list_for_run(session, package_id, run_id)]
        effective_reqs, _c, _b, _s = _apply_reviews_to_result(result, prior_events)

        target_res = next(
            (r for r in effective_reqs if r.get("target_key") == body.target_key or r.get("field") == body.target_key),
            None,
        )
        if target_res is None and body.action not in ("confirm_relation", "reject_relation"):
            raise HTTPException(status_code=404, detail=f"Target '{body.target_key}' not found in this run.")

        if body.selected_candidate_id and target_res is not None:
            valid_cids = {a.get("candidate_id") for a in target_res.get("alternatives", [])}
            if body.selected_candidate_id not in valid_cids:
                raise HTTPException(status_code=404, detail="Selected candidate does not belong to this target.")

        next_rev = current_rev + 1
        ev = ReviewRepo.create(
            session,
            package_id=package_id,
            run_id=run_id,
            target_key=target_res["target_key"] if target_res else body.target_key,
            action=body.action,
            selected_candidate_id=body.selected_candidate_id,
            selected_relation_id=body.selected_relation_id,
            prior_interpretation={
                "status": target_res.get("status"),
                "disposition": target_res.get("disposition"),
                "effective_value": target_res.get("effective_value"),
            } if target_res else None,
            new_interpretation=body.new_interpretation,
            rationale=body.rationale.strip(),
            base_fingerprint=target_res.get("base_fingerprint") if target_res else None,
            report_revision=next_rev,
            idempotency_key=idem_key,
        )
        session.commit()
        session.refresh(ev)
        ev_dict = _serialize_review_event(ev)
        all_events = prior_events + [ev_dict]
        _, _, blocking_reasons, review_status = _apply_reviews_to_result(result, all_events)

    return {
        "event": ev_dict,
        "report_revision": next_rev,
        "review_status": review_status,
        "blocking_reasons": blocking_reasons,
    }


# ---------------------------------------------------------------------------
# Checklist
# ---------------------------------------------------------------------------

@router.patch("/{package_id}/runs/{run_id}/checklist/{item_id}")
def update_checklist_item(package_id: str, run_id: str, item_id: str,
                          body: PatchChecklistRequest):
    with session_scope() as session:
        _require_package(session, package_id)
        _require_run(session, package_id, run_id)
        ok = ChecklistRepo.mark(
            session,
            item_id,
            body.completed,
            body.notes,
            package_id=package_id,
            run_id=run_id,
        )
        session.commit()
    if not ok:
        raise HTTPException(status_code=404, detail="Checklist item not found.")
    return {"item_id": item_id, "completed": body.completed}


# ---------------------------------------------------------------------------
# Evidence preview
# ---------------------------------------------------------------------------

@router.get("/{package_id}/runs/{run_id}/evidence/{evidence_id}")
def get_evidence(package_id: str, run_id: str, evidence_id: str):
    """Return an evidence record and validate it belongs to this run."""
    with session_scope() as session:
        _require_package(session, package_id)
        run = _require_run(session, package_id, run_id)
        if run.status != "done" or not run.result_path:
            raise HTTPException(status_code=409, detail="Run not complete.")
        result_path = run.result_path

    if not Path(result_path).is_file():
        raise HTTPException(status_code=404, detail="Run result file not found.")

    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    evidence = result.get("evidence", [])
    for idx, ev in enumerate(evidence):
        if (
            ev.get("evidence_id") == evidence_id
            or ev.get("block_id") == evidence_id
            or str(idx) == evidence_id
        ):
            return ev
    raise HTTPException(status_code=404, detail="Evidence record not found.")


@router.get("/{package_id}/runs/{run_id}/documents/{doc_id}/preview")
def preview_run_document(
    package_id: str,
    run_id: str,
    doc_id: str,
    page: int = Query(default=1, ge=1),
    sheet: Optional[str] = Query(default=None),
    start_row: int = Query(default=1, ge=1),
    max_rows: int = Query(default=25, ge=1, le=50),
    max_cols: int = Query(default=15, ge=1, le=25),
    paragraph_index: Optional[int] = Query(default=None, ge=1),
):
    """Return a bounded, run-specific preview for PDF, image, DOCX, or spreadsheet."""
    with session_scope() as session:
        _require_package(session, package_id)
        run = _require_run(session, package_id, run_id)
        if not run.input_manifest:
            raise HTTPException(status_code=404, detail="Run manifest not found.")
        manifest = json.loads(run.input_manifest)
        doc_entry = next(
            (d for d in manifest.get("documents", []) if d.get("document_id") == doc_id),
            None,
        )
        if doc_entry is None:
            raise HTTPException(status_code=404, detail="Document not found in this run.")
        storage_key = doc_entry["storage_key"]
        display_name = doc_entry["display_name"]

    file_path = _resolve_upload_path(storage_key)
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Stored document file not found.")

    suffix = Path(display_name).suffix.lower()

    if suffix == ".pdf":
        import fitz
        with fitz.open(str(file_path)) as pdf:
            if page > pdf.page_count:
                raise HTTPException(status_code=404, detail="Requested page out of range.")
            pix = pdf[page - 1].get_pixmap(dpi=150)
            return Response(content=pix.tobytes("png"), media_type="image/png")

    if suffix in (".jpg", ".jpeg", ".png"):
        from PIL import Image, ImageOps
        with Image.open(file_path) as img:
            oriented = ImageOps.exif_transpose(img)
            oriented.thumbnail((1600, 1600))
            buf = io.BytesIO()
            oriented.save(buf, format="PNG")
            return Response(content=buf.getvalue(), media_type="image/png")

    if suffix == ".docx":
        from ingestion.package_adapter import extract_document_package_data
        extracted = extract_document_package_data(
            file_path, document_id=doc_id, display_name=display_name
        )
        blocks = extracted.get("blocks", [])
        if paragraph_index is not None:
            start = max(0, paragraph_index - 3)
            blocks = blocks[start:start + 12]
        else:
            blocks = blocks[:20]
        return {
            "kind": "docx",
            "document_id": doc_id,
            "display_name": display_name,
            "blocks": blocks,
        }

    if suffix in (".xlsx", ".xls", ".csv"):
        # The analysis summary caps stored cells at 500. A wide XLS template
        # can exhaust that on row 3, before any cited items. Window the source.
        from ingestion.spreadsheet import read_csv, read_xls, read_xlsx
        reader = {".xls": read_xls, ".xlsx": read_xlsx, ".csv": read_csv}[suffix]
        blocks = reader(file_path, document_id=doc_id)
        sheets = []
        for b in blocks:
            s_name = (b.get("locator") or {}).get("sheet")
            if s_name and s_name not in sheets:
                sheets.append(s_name)
        target_sheet = sheet or (sheets[0] if sheets else "Sheet1")
        sheet_blocks = [
            b for b in blocks
            if (b.get("locator") or {}).get("sheet") == target_sheet
            and (b.get("locator") or {}).get("col", 1) <= max_cols
        ]
        # Always include row 1 header + requested window [start_row, start_row + max_rows)
        rows_map: dict[int, list[dict[str, Any]]] = {}
        for b in sheet_blocks:
            r_num = int((b.get("locator") or {}).get("row") or 0)
            if r_num == 1 or (start_row <= r_num < start_row + max_rows):
                rows_map.setdefault(r_num, []).append(b)
        bounded_rows = [
            {
                "row": r_num,
                "cells": sorted(rows_map[r_num], key=lambda x: x["locator"]["col"]),
            }
            for r_num in sorted(rows_map)
        ]
        return {
            "kind": "spreadsheet",
            "document_id": doc_id,
            "display_name": display_name,
            "sheets": sheets,
            "active_sheet": target_sheet,
            "start_row": start_row,
            "rows": bounded_rows,
        }

    raise HTTPException(status_code=415, detail="Preview not supported for this file format.")


# ---------------------------------------------------------------------------
# Chat (package-scoped, language-aware)
# ---------------------------------------------------------------------------

@router.post("/{package_id}/runs/{run_id}/ask")
def ask_package(package_id: str, run_id: str, body: AskRequest):
    """Answer a question grounded in this run's documents."""
    with session_scope() as session:
        pkg = _require_package(session, package_id)
        run = _require_run(session, package_id, run_id)

        raw_lang = body.language or run.language or pkg.language or "en"
        try:
            lang = validate_language(raw_lang)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

        if run.status != "done" or not run.result_path:
            raise HTTPException(status_code=409, detail="Run not complete.")
        result_path = run.result_path

        # Resolve primary PDF path strictly from the run's immutable manifest
        primary_path = None
        if run.input_manifest:
            try:
                manifest = json.loads(run.input_manifest)
                for item in manifest.get("documents", []):
                    if item.get("included", True) and item.get("storage_key"):
                        sp = _resolve_upload_path(item["storage_key"])
                        if sp.is_file() and sp.suffix.lower() == ".pdf":
                            primary_path = str(sp)
                            break
            except Exception:
                primary_path = None

    if not primary_path:
        return {
            "answer": t("quick.ocr_unavailable", lang),
            "citations": [],
            "confidence": "LOW",
            "language": lang,
        }

    from tender_extraction.qa import DocumentChatSession

    session_key = f"{package_id}:{run_id}"
    if not hasattr(ask_package, "_sessions"):
        ask_package._sessions = {}  # type: ignore[attr-defined]
    if session_key not in ask_package._sessions:
        ask_package._sessions[session_key] = DocumentChatSession(
            primary_path, persist_dir=":memory:", force_reindex=True
        )

    qa_session = ask_package._sessions[session_key]
    extracted = json.loads(Path(result_path).read_text(encoding="utf-8"))
    answer = qa_session.ask(body.question, extracted)
    answer["language"] = lang
    return answer


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

@router.get("/{package_id}/runs/{run_id}/export")
def export_run(
    package_id: str,
    run_id: str,
    language: Optional[str] = Query(default=None),
    download: bool = Query(default=False),
):
    """Export the run report as structured JSON (excludes paths, keys, prompts)."""
    report = get_report(package_id, run_id, language=language, lot=None)
    report.pop("result_path", None)
    if download:
        lang = report.get("language") or "en"
        return Response(
            content=json.dumps(report, indent=2, ensure_ascii=False),
            media_type="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="tenderaudit-{package_id[:8]}-{lang}.json"'
            },
        )
    return report


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _media_type(suffix: str) -> Optional[str]:
    _MAP = {
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ".xls": "application/vnd.ms-excel",
        ".csv": "text/csv",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
    }
    return _MAP.get(suffix)
