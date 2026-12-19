"""Benchmark the representative PDFs, ten reserve PDFs or two Hindi packages."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "eval" / "batch_c" / "public_manifest.json"
REPRESENTATIVE = ("H26", "H27", "H31")


def _instrument(metrics: dict) -> None:
    from tender_extraction import extraction, retrieval

    original_call = extraction._call_llm

    def measured_call(model, prompt, message="LLM generating", *args, **kwargs):
        started = time.perf_counter()
        try:
            response = original_call(model, prompt, message, *args, **kwargs)
        except Exception:
            metrics["llm_failed_calls"] += 1
            raise
        finally:
            metrics["llm_call_seconds"] += time.perf_counter() - started
        metrics["llm_calls"] += 1
        return response

    extraction._call_llm = measured_call

    original_build = retrieval.HybridRetriever.build_index

    def measured_build(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            return original_build(self, *args, **kwargs)
        finally:
            metrics["retrieval_index_seconds"] += time.perf_counter() - started

    retrieval.HybridRetriever.build_index = measured_build


def _run_document(client, source: Path, destination: Path, mode: str) -> dict:
    started = time.perf_counter()
    result = {"sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    try:
        tender_id = client.post("/tenders", json={"title": source.stem}).raise_for_status().json()["id"]
        base = f"/tenders/{tender_id}"
        client.post(base + "/documents", files={"file": (source.name, source.read_bytes())}).raise_for_status()
        run_id = client.post(base + "/runs", json={"mode": mode, "language": "en"}).raise_for_status().json()["run_id"]
        endpoint = f"{base}/runs/{run_id}"
        timeout = 600 if mode == "full" else 300
        while time.perf_counter() - started < timeout:
            state = client.get(endpoint).raise_for_status().json()
            if state["status"] not in {"queued", "running"}:
                break
            time.sleep(0.1)
        if state["status"] != "done":
            raise RuntimeError(f"Analysis ended with status {state['status']!r}")
        report = client.get(endpoint + "/export").raise_for_status().json()
        (destination / f"{source.stem}.json").write_text(
            json.dumps(report, ensure_ascii=False),
            encoding="utf-8",
        )
        documents = report.get("coverage", {}).get("documents", [])
        result.update(
            report_mode=report.get("mode"),
            review_status=report.get("review_status"),
            inference_plans=[document.get("inference_plan") for document in documents],
            llm_telemetry=[
                document.get("llm_telemetry") for document in documents
            ],
            review_notes=report.get("review_notes", []),
        )
    except Exception as exc:
        result["failed"] = f"{type(exc).__name__}: {str(exc)[:240]}"
    result["seconds"] = round(time.perf_counter() - started, 3)
    print(f"{source.stem}: {result.get('failed', 'OK')} {result['seconds']}s", flush=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--mode", choices=("quick", "full"), required=True)
    parser.add_argument("--suite", choices=("representative", "pdf", "zip"), default="representative")
    args = parser.parse_args()

    destination = args.destination.resolve()
    if destination.exists():
        raise FileExistsError("Refusing to overwrite benchmark output")
    holdout = args.holdout.resolve()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    paths = []
    names = REPRESENTATIVE
    if args.suite == "pdf":
        names = ("H23", "H25", "H26", "H27", "H28", "H29", "H31", "H34", "H35", "H38")
    elif args.suite == "zip":
        names = ()
        paths = [holdout / f"work_{n}.zip" for n in (121718, 121729)]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
    for name in names:
        source = holdout / f"{name}.pdf"
        if not source.is_file():
            raise FileNotFoundError(source)
        actual = hashlib.sha256(source.read_bytes()).hexdigest()
        if actual != manifest[name]["sha256"]:
            raise RuntimeError(f"{name} does not match the frozen public manifest")
        paths.append(source)

    destination.mkdir(parents=True)
    os.environ.update(
        TENDERAUDIT_POLL_SECONDS="0.05",
        OCR_BACKEND="tesseract",
        OCR_LANG="eng+hin",
        OMP_THREAD_LIMIT="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHON_DOTENV_DISABLED="1",
    )
    if args.mode == "full":
        os.environ["LLM_PROVIDER"] = "local_gpu"
        os.environ["LLM_TIMEOUT_SECONDS"] = "360"
        os.environ["LLM_MODEL_PATH"] = str(ROOT / "models" / "qwen2.5-3b-instruct-q4_k_m.gguf")

    metrics = {
        "llm_calls": 0,
        "llm_failed_calls": 0,
        "llm_call_seconds": 0.0,
        "retrieval_index_seconds": 0.0,
    }
    stats = {}
    log_path = destination / "benchmark.log"
    with tempfile.TemporaryDirectory(prefix="ta-d21-") as temp_dir:
        os.environ["TENDERAUDIT_DB"] = str(Path(temp_dir) / "audit.db")
        os.environ["TENDERAUDIT_UPLOAD_DIR"] = str(Path(temp_dir) / "uploads")
        previous_cwd = Path.cwd()
        os.chdir(temp_dir)
        try:
            sys.path.insert(0, str(ROOT))
            import api.main as api_main
            _instrument(metrics)
            with log_path.open("w", encoding="utf-8") as log, contextlib.redirect_stderr(log):
                with TestClient(api_main.app) as client:
                    for source in paths:
                        before = dict(metrics)
                        row = _run_document(client, source, destination, args.mode)
                        row["instrumentation"] = {
                            key: metrics[key] - before[key] for key in metrics
                        }
                        stats[source.stem] = row
                        (destination / "stats.json").write_text(
                            json.dumps(stats, indent=2, ensure_ascii=False),
                            encoding="utf-8",
                        )
        finally:
            os.chdir(previous_cwd)
    return 0 if all("failed" not in row for row in stats.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
