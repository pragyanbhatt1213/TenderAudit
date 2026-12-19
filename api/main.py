from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field
import asyncio
import hashlib
import io
import math
import uuid, json, os, threading, queue
import time
from pathlib import Path
import logging
from typing import Literal, Optional

from tender_extraction.config import (
    configure_runtime,
    config,
    has_runtime_api_key,
)
from storage.database import dispose_engine, init_db
from api.tenders import router as tenders_router, start_worker, stop_worker


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialise SQLite via Alembic and manage the single tender worker."""
    init_db()
    start_worker()
    try:
        yield
    finally:
        stop_worker()
        dispose_engine()


app = FastAPI(title="TenderAudit", lifespan=lifespan)
app.add_middleware(CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"], allow_headers=["*"])

app.include_router(tenders_router)

jobs = {}          # job_id -> job dict (includes chat_history list)
_jobs_lock = threading.Lock()   # protect jobs dict reads/writes
chat_sessions = {} # job_id -> DocumentChatSession
chat_session_locks: dict = {}  # job_id -> threading.Lock  (prevents concurrent init)
job_queue = queue.Queue()
UPLOAD_DIR = Path("uploads"); UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR = Path("outputs"); OUTPUT_DIR.mkdir(exist_ok=True)
PROFILE_PATH = Path("company_profile.json")
SUPPORTED_UPLOAD_SUFFIXES = {".pdf", ".docx", ".jpg", ".jpeg", ".png"}
SCORE_POLICY_VERSION = 2

_MAX_FILE_SIZE_BYTES = config.max_file_size_mb * 1024 * 1024
_profile_lock = threading.Lock()
_score_locks_guard = threading.Lock()
_score_locks: dict[str, threading.Lock] = {}

logger = logging.getLogger("uvicorn")


def _update_job(job_id: str, updates: dict) -> bool:
    """Apply a job mutation while holding the shared jobs lock."""
    with _jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            return False
        job.update(updates)
        return True


def _normalize_profile(profile: dict) -> dict:
    normalized = dict(profile)
    if "avg_annual_turnover_3yr" not in normalized and "annual_turnover" in normalized:
        normalized["avg_annual_turnover_3yr"] = normalized["annual_turnover"]
    if "years_of_experience" not in normalized and "experience_years" in normalized:
        normalized["years_of_experience"] = normalized["experience_years"]
    normalized.pop("profile_hash", None)
    normalized["is_configured"] = _profile_is_configured(normalized)
    return normalized


def _profile_is_configured(profile: dict) -> bool:
    if not str(profile.get("company_name") or "").strip():
        return False
    turnover = profile.get("avg_annual_turnover_3yr", profile.get("annual_turnover"))
    experience = profile.get("years_of_experience", profile.get("experience_years"))
    if isinstance(turnover, bool) or isinstance(experience, bool):
        return False
    try:
        values = (float(turnover), float(experience))
    except (TypeError, ValueError):
        return False
    return all(math.isfinite(value) and value >= 0 for value in values)


def _profile_hash(profile: dict) -> str:
    relevant = {
        key: value
        for key, value in profile.items()
        if key not in {"is_configured", "profile_hash"}
    }
    encoded = json.dumps(
        relevant,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_company_profile() -> dict:
    with _profile_lock:
        if PROFILE_PATH.exists():
            saved = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        else:
            saved = {}
    profile = _normalize_profile(saved if isinstance(saved, dict) else {})
    profile["profile_hash"] = _profile_hash(profile)
    return profile


def _get_score_lock(job_id: str) -> threading.Lock:
    with _score_locks_guard:
        lock = _score_locks.get(job_id)
        if lock is None:
            lock = threading.Lock()
            _score_locks[job_id] = lock
        return lock


def _score_job(job_id: str, profile: dict, result: dict | None = None) -> dict:
    if not profile.get("is_configured"):
        raise HTTPException(status_code=409, detail="A configured bidder profile is required.")

    with _jobs_lock:
        if jobs.get(job_id, {}).get("quick"):
            raise HTTPException(status_code=409, detail="Run full AI analysis before scoring.")
    profile_hash = _profile_hash(profile)
    cache_path = OUTPUT_DIR / f"{job_id}_score.json"
    with _get_score_lock(job_id):
        score_cache = {}
        if cache_path.is_file():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(cached, dict) and cached.get("policy_version") == SCORE_POLICY_VERSION:
                    stored_scores = cached.get("scores")
                    if isinstance(stored_scores, dict):
                        score_cache.update({
                            key: value
                            for key, value in stored_scores.items()
                            if isinstance(value, dict)
                        })
                    if (
                        cached.get("profile_hash")
                        and isinstance(cached.get("score"), dict)
                    ):
                        score_cache[cached["profile_hash"]] = cached["score"]
                score = score_cache.get(profile_hash)
                if isinstance(score, dict):
                    _update_job(job_id, {
                        "match_score": score.get("match_score"),
                        "match_data": score,
                        "score_profile_hash": profile_hash,
                    })
                    return score
            except (OSError, ValueError, TypeError) as exc:
                logger.warning("Could not read cached score for %s: %s", job_id, exc)

        if result is None:
            with _jobs_lock:
                job = dict(jobs.get(job_id, {}))
            result_path = job.get("result_path")
            if not result_path or not Path(result_path).is_file():
                raise HTTPException(status_code=409, detail="Tender extraction result is unavailable.")
            result = json.loads(Path(result_path).read_text(encoding="utf-8"))

        from tender_extraction.scoring import score_tender_match

        score = score_tender_match(profile, result)
        score["profile_hash"] = profile_hash
        score_cache[profile_hash] = score
        temporary_path = cache_path.with_suffix(".tmp")
        temporary_path.write_text(
            json.dumps({
                "policy_version": SCORE_POLICY_VERSION,
                "profile_hash": profile_hash,
                "score": score,
                "scores": score_cache,
            }, indent=2),
            encoding="utf-8",
        )
        temporary_path.replace(cache_path)
        _update_job(job_id, {
            "match_score": score.get("match_score"),
            "match_data": score,
            "score_profile_hash": profile_hash,
        })
        return score



def _worker():
    """Process extraction jobs sequentially in a daemon thread."""
    while True:
        try:
            job_data = job_queue.get()
            if job_data is None:
                break
            job_id, file_path = job_data
            _run_pipeline(job_id, file_path)
        except Exception as exc:
            logger.error(f"Worker error: {exc}")
        finally:
            job_queue.task_done()

threading.Thread(target=_worker, daemon=True).start()



class AskRequest(BaseModel):
    question: str


class RuntimeRequest(BaseModel):
    mode: Literal["auto", "gemini", "openai", "local_gpu", "local_cpu", "local"]
    cloud_provider: Optional[Literal["gemini", "openai"]] = None
    api_key: Optional[str] = Field(default=None, max_length=8192)


@app.get("/runtime")
@app.get("/api/runtime")
def get_runtime():
    from tender_extraction.extraction import get_runtime_status

    return get_runtime_status()


@app.post("/runtime")
@app.post("/api/runtime")
def update_runtime(payload: RuntimeRequest):
    cloud_modes = {"gemini", "openai"}
    if payload.mode in cloud_modes:
        if payload.cloud_provider and payload.cloud_provider != payload.mode:
            raise HTTPException(
                status_code=422,
                detail="cloud_provider must match the selected cloud mode.",
            )
        if not (payload.api_key or "").strip() and not has_runtime_api_key(payload.mode):
            raise HTTPException(
                status_code=400,
                detail=f"{payload.mode.title()} mode requires an API key.",
            )
    elif payload.cloud_provider or (payload.api_key or "").strip():
        raise HTTPException(
            status_code=422,
            detail="API keys can only be supplied for a cloud inference mode.",
        )

    try:
        configure_runtime(
            payload.mode,
            cloud_provider=payload.cloud_provider,
            api_key=payload.api_key,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    from tender_extraction.extraction import get_runtime_status

    return get_runtime_status()



def _resolve_upload_path(job_id: str, filename: str | None) -> Path:
    suffix = Path(filename or "").suffix.lower()
    if suffix not in SUPPORTED_UPLOAD_SUFFIXES:
        raise ValueError(f"Unsupported upload type: {suffix or 'unknown'}")
    return UPLOAD_DIR / f"{job_id}{suffix}"


def _resolve_job_source(job: dict) -> Path:
    """Resolve a stored upload path and ensure it stays inside the upload directory."""
    file_path = job.get("file_path")
    if not file_path:
        raise HTTPException(status_code=404, detail="Source document is unavailable.")
    upload_root = UPLOAD_DIR.resolve()
    try:
        resolved = Path(file_path).resolve(strict=True)
        if os.path.commonpath([str(upload_root), str(resolved)]) != str(upload_root):
            raise HTTPException(status_code=400, detail="Invalid source document path.")
    except (OSError, ValueError):
        raise HTTPException(status_code=404, detail="Source document is unavailable.")
    return resolved



@app.post("/upload")
async def upload(file: UploadFile = File(...), quick: bool = False):
    if quick and Path(file.filename or "").suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Quick review requires a PDF.")
    now = time.time()
    job_id = str(uuid.uuid4())[:8]
    try:
        file_path = _resolve_upload_path(job_id, file.filename)
    except ValueError as exc:
        return {"error": str(exc)}

    total_bytes = 0
    chunk_size = 64 * 1024
    oversized = False
    with file_path.open("wb") as f:
        while True:
            chunk = await file.read(chunk_size)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > _MAX_FILE_SIZE_BYTES:
                oversized = True
                break
            f.write(chunk)
    if oversized:
        file_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {_MAX_FILE_SIZE_BYTES // (1024*1024)} MB.",
        )

    with _jobs_lock:
        jobs[job_id] = {
            "status": "queued", "progress": 0,
            "message": "Waiting in queue...", "filename": file.filename,
            "job_id": job_id, "result_path": None, "quick": quick,
            "created_at": now, "started_at": None, "updated_at": now,
            "file_path": str(file_path),
            "chat_history": [],   # server-side persistent chat history
        }
    job_queue.put((job_id, str(file_path)))
    return {"job_id": job_id, "filename": file.filename}



def _run_pipeline(job_id: str, file_path: str):
    heartbeat_stop = threading.Event()
    try:
        import sys; sys.path.insert(0, ".")

        with _jobs_lock:
            if job_id not in jobs:
                return
            quick = jobs[job_id].get("quick", False)
        started_at = time.time()
        _update_job(job_id, {"started_at": started_at, "updated_at": started_at})
        stage_state = {"message": "Starting pipeline...", "progress": 5}

        def _heartbeat():
            while not heartbeat_stop.wait(5):
                with _jobs_lock:
                    job = jobs.get(job_id)
                    if job is None or job.get("status") != "running":
                        continue
                    elapsed = int(time.time() - started_at)
                    job["message"] = f"{stage_state['message']} ({elapsed}s)"
                    job["updated_at"] = time.time()

        threading.Thread(target=_heartbeat, daemon=True).start()

        _update_job(job_id, {
            "status": "running",
            "progress": 5,
            "message": "Starting pipeline...",
            "updated_at": time.time(),
        })

        def _progress(pct: int, msg: str):
            with _jobs_lock:
                stage_state.update({"message": msg, "progress": pct})
                job = jobs.get(job_id)
                if job is not None:
                    job.update({
                        "progress": pct,
                        "message": msg,
                        "status": "running",
                        "updated_at": time.time(),
                    })

        output_path = str(OUTPUT_DIR / f"{job_id}.json")
        if quick:
            from tender_extraction.evidence import quick_review

            _progress(30, "Reading PDF text, scans and financial tables…")
            result = quick_review(file_path)
            Path(output_path).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        else:
            from tender_extraction.main import TenderExtractionPipeline

            pipeline = TenderExtractionPipeline(job_id=job_id, persist_dir=":memory:")
            result = pipeline.run(file_path, output_path=output_path, progress_callback=_progress)

        profile = _load_company_profile() if not quick else {}
        if profile.get("is_configured"):
            try:
                _update_job(job_id, {"message": "Ranking against bidder profile..."})
                _score_job(job_id, profile, result)
            except Exception as exc:
                logger.warning("Auto-scoring failed for %s: %s", job_id, exc)

        specs = len(result.get("technical_specifications", []))
        deliverables = len(result.get("scope_of_work", {}).get("deliverables", []))
        with _jobs_lock:
            job = jobs.get(job_id)
            match_score = job.get("match_score") if job is not None else None
        msg = f"Complete — {specs} specs, {deliverables} deliverables"
        if quick:
            msg = f"Quick review · {len(result['evidence'])} source rows"
        if match_score is not None:
            msg += f" (Match: {match_score}%)"

        _update_job(job_id, {
            "progress": 100,
            "status": "done",
            "result_path": output_path,
            "message": msg,
            "updated_at": time.time(),
        })

    except Exception as exc:
        _update_job(job_id, {
            "status": "error",
            "message": str(exc),
            "updated_at": time.time(),
        })
    finally:
        heartbeat_stop.set()



@app.get("/jobs")
def list_jobs():
    with _jobs_lock:
        return [
            {k: v for k, v in job.items() if k != "chat_history"}
            for job in jobs.values()
        ]

@app.get("/jobs/{job_id}/status")
def get_status(job_id: str):
    with _jobs_lock:
        if job_id not in jobs:
            return {"error": "not found"}
        return {k: v for k, v in jobs[job_id].items() if k != "chat_history"}

@app.get("/jobs/{job_id}/result")
def get_result(job_id: str):
    with _jobs_lock:
        job = dict(jobs[job_id]) if job_id in jobs else None
    if not job or job["status"] != "done":
        return {"error": "not ready"}
    return json.loads(Path(job["result_path"]).read_text(encoding="utf-8"))


@app.post("/jobs/{job_id}/corrigendum")
async def upload_corrigendum(job_id: str, file: UploadFile = File(...)):
    with _jobs_lock:
        job = dict(jobs[job_id]) if job_id in jobs else None
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job.get("status") != "done" or not job.get("result_path"):
        raise HTTPException(status_code=409, detail="The base tender job must be completed.")
    if Path(file.filename or "").suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Corrigendum uploads must be PDF files.")

    corrigendum_id = f"{job_id}_corr_{uuid.uuid4().hex[:6]}"
    try:
        corrigendum_path = _resolve_upload_path(corrigendum_id, file.filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    total_bytes = 0
    try:
        with corrigendum_path.open("wb") as target:
            while True:
                chunk = await file.read(64 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > _MAX_FILE_SIZE_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds maximum allowed size of {_MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB.",
                    )
                target.write(chunk)
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="The uploaded corrigendum is empty.")

        from tender_extraction.corrigendum import diff_corrigendum
        from tender_extraction.main import TenderExtractionPipeline

        base_result = json.loads(Path(job["result_path"]).read_text(encoding="utf-8"))
        extraction_output = OUTPUT_DIR / f"{corrigendum_id}.json"
        pipeline = TenderExtractionPipeline(
            job_id=corrigendum_id,
            persist_dir=":memory:",
        )
        revised_result = await asyncio.to_thread(
            pipeline.run,
            str(corrigendum_path),
            output_path=str(extraction_output),
        )
        report = diff_corrigendum(base_result, revised_result)
        report_path = OUTPUT_DIR / f"{job_id}_corrigendum_diff.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        _update_job(job_id, {"corrigendum_diff_path": str(report_path)})
        return report
    finally:
        await file.close()
        corrigendum_path.unlink(missing_ok=True)
        extraction_output = OUTPUT_DIR / f"{corrigendum_id}.json"
        extraction_output.unlink(missing_ok=True)


@app.get("/jobs/{job_id}/corrigendum")
def get_corrigendum_diff(job_id: str):
    with _jobs_lock:
        job = dict(jobs[job_id]) if job_id in jobs else None
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    diff_path = job.get("corrigendum_diff_path")
    if not diff_path or not Path(diff_path).is_file():
        raise HTTPException(status_code=404, detail="No corrigendum comparison is available.")
    return json.loads(Path(diff_path).read_text(encoding="utf-8"))


@app.get("/jobs/{job_id}/page/{page_num}")
def get_job_page(
    job_id: str,
    page_num: int,
    bbox: str | None = None,
    highlight_text: str | None = None,
):
    if page_num < 1:
        raise HTTPException(status_code=400, detail="Page numbers are 1-indexed.")
    with _jobs_lock:
        job = dict(jobs[job_id]) if job_id in jobs else None
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job.get("status") != "done":
        raise HTTPException(status_code=409, detail="The document is not ready for preview.")
    source_path = _resolve_job_source(job)
    suffix = source_path.suffix.lower()

    if suffix in {".jpg", ".jpeg", ".png"}:
        if page_num != 1:
            raise HTTPException(status_code=404, detail="Image documents contain only page 1.")
        from PIL import Image, ImageOps

        with Image.open(source_path) as source_image:
            image = ImageOps.exif_transpose(source_image).convert("RGB")
            output = io.BytesIO()
            image.save(output, format="PNG")
        return Response(content=output.getvalue(), media_type="image/png")
    if suffix != ".pdf":
        raise HTTPException(status_code=400, detail="Page preview is supported for PDF and image files.")

    import fitz

    with fitz.open(str(source_path)) as document:
        if page_num > len(document):
            raise HTTPException(status_code=404, detail="Page number is outside the document.")
        page = document[page_num - 1]
        if bbox:
            try:
                coords = [float(value) for value in bbox.split(",")]
            except ValueError:
                raise HTTPException(status_code=400, detail="bbox must contain four numeric coordinates.")
            if len(coords) != 4 or not all(math.isfinite(value) for value in coords):
                raise HTTPException(status_code=400, detail="bbox must contain four finite coordinates.")
            rect = fitz.Rect(coords)
            if rect.is_empty or rect.is_infinite:
                raise HTTPException(status_code=400, detail="bbox must describe a non-empty rectangle.")
            rect &= page.rect
            if not rect.is_empty:
                annotation = page.add_highlight_annot(rect)
                annotation.set_colors(stroke=(1.0, 0.72, 0.2))
                annotation.set_opacity(0.38)
                annotation.update()
        elif highlight_text:
            rectangles = page.search_for(highlight_text[:1000])
            if rectangles:
                annotation = page.add_highlight_annot(rectangles)
                annotation.set_colors(stroke=(1.0, 0.72, 0.2))
                annotation.set_opacity(0.38)
                annotation.update()
        pixmap = page.get_pixmap(matrix=fitz.Matrix(150 / 72, 150 / 72), alpha=False)
        return Response(content=pixmap.tobytes("png"), media_type="image/png")


@app.delete("/jobs/{job_id}")
def delete_job(job_id: str):
    session = chat_sessions.pop(job_id, None)
    if session is not None:
        try:
            session.close()
        except Exception:
            pass
    with _jobs_lock:
        jobs.pop(job_id, None)
    return {"deleted": job_id}



@app.post("/jobs/{job_id}/ask")
def ask_document(job_id: str, payload: AskRequest):
    with _jobs_lock:
        job = dict(jobs[job_id]) if job_id in jobs else None
    if not job:
        return {"error": "not found"}

    question = (payload.question or "").strip()
    if not question:
        return {"error": "question is required"}

    file_path = job.get("file_path")
    if not file_path or not Path(file_path).exists():
        return {"error": "source document is unavailable"}

    if job_id not in chat_session_locks:
        chat_session_locks[job_id] = threading.Lock()
    lock = chat_session_locks[job_id]

    with lock:
        session = chat_sessions.get(job_id)
        if session is None:
            import sys; sys.path.insert(0, ".")
            from tender_extraction.qa import DocumentChatSession

            # ":memory:" avoids ALL file-locking issues — the QA index only
            # needs to live as long as the server process, so disk persistence
            # gives us nothing but problems (concurrent access errors on reload).
            session = DocumentChatSession(
                file_path,
                persist_dir=":memory:",
                force_reindex=True,   # always fresh — no stale cache to worry about
            )
            chat_sessions[job_id] = session

    try:
        extracted_result = None
        result_path = job.get("result_path")
        if result_path and Path(result_path).is_file():
            extracted_result = json.loads(Path(result_path).read_text(encoding="utf-8"))
        answer_data = session.ask(question, extracted_result)

        with _jobs_lock:
            current_job = jobs.get(job_id)
            if current_job is not None:
                current_job["chat_history"].append({
                    "id": str(uuid.uuid4())[:8],
                    "ts": time.time(),
                    "question": question,
                    "answer": answer_data,
                })
        return answer_data

    except Exception as exc:
        logger.error(f"ask_document error for {job_id}: {exc}")
        return {"error": str(exc)}


@app.get("/jobs/{job_id}/history")
def get_chat_history(job_id: str):
    """Return the full server-side chat history so the client can restore it."""
    with _jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return {"error": "not found"}
        return {"history": list(job.get("chat_history", []))}


@app.delete("/jobs/{job_id}/history")
def clear_chat_history(job_id: str):
    """Wipe the chat history for a job."""
    with _jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return {"error": "not found"}
        job["chat_history"] = []
    return {"cleared": True}



@app.get("/profile")
@app.get("/company-profile")
def get_profile():
    return _load_company_profile()

@app.post("/profile")
@app.post("/company-profile")
def update_profile(profile: dict):
    normalized = _normalize_profile(profile)
    with _profile_lock:
        PROFILE_PATH.write_text(
            json.dumps(
                {
                    key: value
                    for key, value in normalized.items()
                    if key != "profile_hash"
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    saved_profile = _load_company_profile()
    with _jobs_lock:
        for job in jobs.values():
            job.pop("match_score", None)
            job.pop("match_data", None)
            job.pop("score_profile_hash", None)
    return {
        "status": "success",
        "profile": saved_profile,
        "is_configured": saved_profile["is_configured"],
    }

@app.get("/jobs/{job_id}/score")
def get_job_score(job_id: str):
    with _jobs_lock:
        job = dict(jobs.get(job_id, {}))
    if not job or job["status"] != "done":
        return {"error": "not ready"}

    profile = _load_company_profile()
    if not profile["is_configured"]:
        return {
            "error": "company profile not configured",
            "is_configured": False,
        }
    return _score_job(job_id, profile)


@app.post("/jobs/{job_id}/score")
def evaluate_job_score(job_id: str):
    with _jobs_lock:
        job = dict(jobs.get(job_id, {}))
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job.get("status") != "done":
        raise HTTPException(status_code=409, detail="Tender extraction is not complete.")

    profile = _load_company_profile()
    if not profile["is_configured"]:
        raise HTTPException(
            status_code=409,
            detail="Save a configured bidder profile before evaluating this tender.",
        )
    return _score_job(job_id, profile)
