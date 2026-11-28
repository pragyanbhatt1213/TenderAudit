"""Run local-model and optional Gemini comparisons against labeled tender PDFs."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Load .env from the project root so GEMINI_API_KEY and other secrets are
# available without having to export them in the caller's shell environment.
try:
    from dotenv import load_dotenv as _load_dotenv
    _load_dotenv(ROOT / ".env")
except ImportError:
    pass  # python-dotenv not installed; rely on the caller to set env vars

from tender_extraction.native_runtime import prepare_native_runtime

prepare_native_runtime()

from tender_extraction.normalization import (
    normalize_indian_state,
    parse_inr_amount,
)

DEFAULT_GROUND_TRUTH = Path(__file__).with_name("sample_ground_truth.json")
DEFAULT_PDF_DIR = Path(__file__).with_name("pdfs")
FIELDS = (
    "emd_amount",
    "turnover_threshold",
    "min_experience_years",
    "required_state",
    "submission_deadline",
)
FIELD_LABELS = {
    "emd_amount": "EMD",
    "turnover_threshold": "Turnover",
    "min_experience_years": "Experience",
    "required_state": "State",
    "submission_deadline": "Deadline",
}
LOCAL_CONFIGS = (
    ("qwen2.5-3b-local", "models/Qwen2.5-3B-Instruct-Q4_K_M.gguf"),
    ("qwen2.5-7b-local", "models/Qwen2.5-7B-Instruct-Q4_K_M.gguf"),
)
GEMINI_CONFIG = "gemini-flash-cloud"
LOGGER = logging.getLogger("tenderaudit.benchmark")


def load_ground_truth(path: Path) -> Dict[str, Any]:
    dataset = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(dataset, dict) or dataset.get("schema_version") != 1:
        raise ValueError("Ground truth must be an object with schema_version 1.")
    if dataset.get("fields") != list(FIELDS):
        raise ValueError(f"Ground-truth fields must be {list(FIELDS)}.")

    tenders = dataset.get("tenders")
    if not isinstance(tenders, list) or not 15 <= len(tenders) <= 20:
        raise ValueError("Ground truth must contain 15 to 20 tender records.")
    seen_ids = set()
    for index, record in enumerate(tenders):
        if not isinstance(record, dict):
            raise ValueError(f"Tender record {index} must be an object.")
        tender_id = record.get("id")
        pdf_name = record.get("pdf")
        if not isinstance(tender_id, str) or not tender_id.strip():
            raise ValueError(f"Tender record {index} has no id.")
        if tender_id in seen_ids:
            raise ValueError(f"Duplicate tender id: {tender_id}")
        seen_ids.add(tender_id)
        if pdf_name is not None and (
            not isinstance(pdf_name, str)
            or Path(pdf_name).name != pdf_name
            or "/" in pdf_name
            or "\\" in pdf_name
            or pdf_name in {".", ".."}
        ):
            raise ValueError(f"Unsafe PDF filename in tender record {tender_id}.")
        if record.get("document_type", "unknown") not in {"digital", "scanned", "unknown"}:
            raise ValueError(f"Invalid document_type for tender {tender_id}.")
        expected = record.get("ground_truth")
        if expected is not None:
            if not isinstance(expected, dict):
                raise ValueError(f"ground_truth for {tender_id} must be an object or null.")
            unknown_fields = set(expected) - set(FIELDS)
            if unknown_fields:
                raise ValueError(
                    f"Unknown ground-truth fields for {tender_id}: {sorted(unknown_fields)}"
                )
            if not any(value is not None for value in expected.values()):
                raise ValueError(f"ground_truth for {tender_id} has no labeled fields.")
    template = dataset.get("annotation_template")
    if not isinstance(template, dict) or set(template) != set(FIELDS):
        raise ValueError("annotation_template must provide every configured field.")
    if any(value is not None for value in template.values()):
        raise ValueError("annotation_template values must be null.")
    return dataset


def labeled_records(dataset: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        record for record in dataset["tenders"]
        if isinstance(record.get("ground_truth"), dict)
        and any(value is not None for value in record["ground_truth"].values())
    ]


def select_records(
    records: List[Dict[str, Any]],
    ids: Optional[str] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    selected = records
    if ids is not None:
        requested = [value.strip() for value in ids.split(",")]
        if not requested or any(not value for value in requested):
            raise ValueError("--ids must be a comma-separated list of tender IDs.")
        if len(set(requested)) != len(requested):
            raise ValueError("--ids cannot contain duplicate tender IDs.")

        by_id = {
            key: record
            for record in records
            for key in (record["id"], record.get("pdf"))
            if key
        }
        unknown = [tender_id for tender_id in requested if tender_id not in by_id]
        if unknown:
            raise ValueError(f"Unknown tender ID(s): {', '.join(unknown)}.")
        selected = [by_id[tender_id] for tender_id in requested]

    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be a positive integer.")
        selected = selected[:limit]
    return selected


def _prediction_fields(result: Dict[str, Any]) -> Dict[str, Any]:
    emd = result.get("emd_and_exemptions") or {}
    eligibility = result.get("eligibility_criteria") or {}
    metadata = result.get("metadata") or result.get("tender_metadata") or {}
    scope = result.get("scope_of_work") or {}
    emd = emd if isinstance(emd, dict) else {}
    eligibility = eligibility if isinstance(eligibility, dict) else {}
    metadata = metadata if isinstance(metadata, dict) else {}
    scope = scope if isinstance(scope, dict) else {}
    locations = result.get("delivery_locations") or []
    if isinstance(locations, dict):
        locations = [locations]
    states = []

    def add_state(value: Any) -> None:
        if (
            isinstance(value, str)
            and value.strip()
            and value.strip().casefold() != "not_found"
        ):
            states.append(value.strip())

    for location in locations:
        if isinstance(location, dict):
            add_state(location.get("state"))
    if isinstance(scope, dict):
        scope_locations = scope.get("locations") or []
        if isinstance(scope_locations, str):
            scope_locations = [scope_locations]
        for location in scope_locations:
            add_state(location)
    for key in ("required_state", "state"):
        add_state(metadata.get(key))
    add_state(result.get("required_state"))

    emd_amount = parse_inr_amount(emd.get("emd_amount"))
    turnover_value = eligibility.get("turnover_threshold")
    if turnover_value is None:
        turnover_value = eligibility.get("min_avg_annual_turnover")
    turnover = parse_inr_amount(turnover_value)
    experience = eligibility.get("min_experience_years")
    try:
        experience_number = float(experience) if experience is not None else None
        experience = (
            int(experience_number)
            if experience_number is not None
            and math.isfinite(experience_number)
            and experience_number.is_integer()
            else None
        )
    except (TypeError, ValueError):
        experience = None

    return {
        "emd_amount": emd_amount,
        "turnover_threshold": turnover,
        "min_experience_years": experience,
        "required_state": states,
        "submission_deadline": metadata.get(
            "submission_deadline",
            result.get("submission_deadline"),
        ),
    }


def _equal(field: str, expected: Any, actual: Any) -> bool:
    if field in {"emd_amount", "turnover_threshold"}:
        expected_value = parse_inr_amount(expected)
        actual_value = parse_inr_amount(actual)
        return expected_value is not None and expected_value == actual_value
    if field == "min_experience_years":
        try:
            return int(expected) == int(actual)
        except (TypeError, ValueError):
            return False
    if field == "required_state":
        expected_state = normalize_indian_state(str(expected))
        if expected_state is None:
            return False
        candidates = actual if isinstance(actual, list) else [actual]
        return any(
            normalize_indian_state(str(value)) == expected_state
            for value in candidates
            if value is not None and str(value).strip().casefold() != "not_found"
        )
    if field == "submission_deadline":
        expected_deadline = _normalize_deadline(expected)
        actual_deadline = _normalize_deadline(actual)
        if expected_deadline is not None and actual_deadline is not None:
            return expected_deadline == actual_deadline
    expected_text = " ".join(str(expected).casefold().split()).rstrip(".")
    actual_text = " ".join(str(actual).casefold().split()).rstrip(".")
    return bool(expected_text) and expected_text == actual_text


def _normalize_deadline(value: Any) -> Optional[tuple[str, Optional[str]]]:
    if value is None:
        return None
    text = " ".join(str(value).casefold().split())
    if not text or text == "not_found":
        return None

    time_match = re.search(
        r"(?<!\d)(\d{1,2}):(\d{2})\s*([ap])\.?m\.?(?!\w)",
        text,
    )
    if time_match:
        hour = int(time_match.group(1)) % 12
        if time_match.group(3) == "p":
            hour += 12
        clock = f"{hour:02d}:{int(time_match.group(2)):02d}"
    else:
        time_match = re.search(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)", text)
        clock = (
            f"{int(time_match.group(1)):02d}:{int(time_match.group(2)):02d}"
            if time_match
            else None
        )

    iso_match = re.search(
        r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)",
        text,
    )
    parsed_date = None
    if iso_match:
        try:
            parsed_date = datetime(
                int(iso_match.group(1)),
                int(iso_match.group(2)),
                int(iso_match.group(3)),
            ).date()
        except ValueError:
            return None
    else:
        day_first_match = re.search(
            r"(?<!\d)(\d{1,2})[./-](\d{1,2})[./-](\d{4})(?!\d)",
            text,
        )
        if day_first_match:
            try:
                parsed_date = datetime(
                    int(day_first_match.group(3)),
                    int(day_first_match.group(2)),
                    int(day_first_match.group(1)),
                ).date()
            except ValueError:
                return None
        else:
            date_text = re.sub(
                r"\b(?:upto|up to|by|hrs?|hours?)\b",
                " ",
                text,
            )
            date_text = re.sub(r"\d{1,2}:\d{2}\s*(?:[ap]\.?m\.?)?", " ", date_text)
            date_text = " ".join(date_text.replace(",", " ").split())
            for date_format in (
                "%d %B %Y",
                "%d %b %Y",
                "%B %d %Y",
                "%b %d %Y",
            ):
                try:
                    parsed_date = datetime.strptime(date_text, date_format).date()
                    break
                except ValueError:
                    continue
    if parsed_date is None:
        return None
    return parsed_date.isoformat(), clock


def _field_accuracy(items: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    items = list(items)
    metrics = {}
    for field in FIELDS:
        labeled = [
            item for item in items
            if item.get("expected", {}).get(field) is not None
        ]
        correct = sum(
            _equal(
                field,
                item["expected"][field],
                item.get("prediction", {}).get(field),
            )
            for item in labeled
        )
        metrics[field] = {
            "correct": correct,
            "total": len(labeled),
            "accuracy": correct / len(labeled) if labeled else None,
        }
    return metrics


def _percentile(values: List[float], percentile: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _latency_summary(values: List[float]) -> Dict[str, Any]:
    return {
        "samples": len(values),
        "p50_seconds": _percentile(values, 0.50),
        "p95_seconds": _percentile(values, 0.95),
    }


def _summarize_configuration(
    name: str,
    status: str,
    items: List[Dict[str, Any]],
) -> Dict[str, Any]:
    successful = [item for item in items if item.get("status") == "completed"]
    latencies = [item["latency_seconds"] for item in successful]
    split = {}
    for doc_type in ("digital", "scanned"):
        matching = [
            item for item in successful if item.get("document_type") == doc_type
        ]
        split[doc_type] = {
            "sample_count": len(matching),
            "field_accuracy": _field_accuracy(matching),
        }
    stages = {}
    for stage in (
        "ingestion_ocr",
        "chunking_retrieval",
        "extraction",
        "validation",
    ):
        stage_values = [
            item.get("stage_latencies_seconds", {}).get(stage)
            for item in successful
        ]
        valid = [
            float(value) for value in stage_values
            if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0
        ]
        stages[stage] = _latency_summary(valid)
    return {
        "name": name,
        "status": status,
        "sample_count": len(successful),
        "field_accuracy": _field_accuracy(successful),
        "ocr_accuracy_split": split,
        "end_to_end_latency_seconds": _latency_summary(latencies),
        "stage_latency_seconds": stages,
        "items": items,
    }


def _classify_pdf(path: Path) -> str:
    import fitz

    with fitz.open(str(path)) as document:
        if not len(document):
            return "unknown"
        for page in document:
            text_count = len(page.get_text().strip())
            area = max(float(page.rect.get_area()), 1.0)
            image_area = sum(
                max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])
                for image in page.get_image_info()
                if (bbox := image.get("bbox")) and len(bbox) == 4
            )
            if (
                text_count < 150
                or min(1.0, image_area / area) >= 0.45
            ):
                return "scanned"
    return "digital"


def _release_local_model() -> None:
    from tender_extraction import extraction

    with extraction._llm_lock:
        model = extraction._llm_instance
        extraction._llm_instance = None
    if model is not None:
        close = getattr(model, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:
                LOGGER.warning("Could not close the previous local model cleanly: %s", exc)
        del model
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _run_local_configuration(
    name: str,
    relative_model_path: str,
    records: List[Dict[str, Any]],
    pdf_dir: Path,
) -> Dict[str, Any]:
    from tender_extraction.config import config
    from tender_extraction.main import TenderExtractionPipeline

    model_path = ROOT / relative_model_path
    if not model_path.is_file():
        return _summarize_configuration(name, "model_missing", [])

    original_model_path = config.llm.model_path
    original_provider = config.llm.provider
    items = []
    try:
        _release_local_model()
        config.llm.model_path = str(model_path)
        config.llm.provider = "local"
        for record in records:
            pdf_name = record.get("pdf")
            if not pdf_name:
                items.append({
                    "tender_id": record["id"],
                    "status": "pdf_not_named",
                    "expected": record["ground_truth"],
                })
                continue
            pdf_path = pdf_dir / pdf_name
            if not pdf_path.is_file():
                items.append({
                    "tender_id": record["id"],
                    "pdf": record["pdf"],
                    "status": "pdf_missing",
                    "expected": record["ground_truth"],
                })
                continue
            document_type = record.get("document_type", "unknown")
            if document_type == "unknown":
                try:
                    document_type = _classify_pdf(pdf_path)
                except Exception as exc:
                    LOGGER.warning("Could not classify %s: %s", pdf_path.name, exc)
                    document_type = "unknown"
            started = time.perf_counter()
            try:
                pipeline = TenderExtractionPipeline(
                    job_id=f"benchmark_{record['id']}",
                    persist_dir=":memory:",
                )
                prediction = pipeline.run(str(pdf_path))
                items.append({
                    "tender_id": record["id"],
                    "pdf": record["pdf"],
                    "document_type": document_type,
                    "status": "completed",
                    "latency_seconds": time.perf_counter() - started,
                    "stage_latencies_seconds": prediction.get(
                        "stage_latencies_seconds", {}
                    ),
                    "expected": record["ground_truth"],
                    "prediction": _prediction_fields(prediction),
                })
            except Exception as exc:
                LOGGER.exception("%s failed on %s", name, pdf_path.name)
                items.append({
                    "tender_id": record["id"],
                    "pdf": record["pdf"],
                    "document_type": document_type,
                    "status": "error",
                    "error": str(exc),
                    "latency_seconds": time.perf_counter() - started,
                    "expected": record["ground_truth"],
                })
    finally:
        _release_local_model()
        config.llm.model_path = original_model_path
        config.llm.provider = original_provider

    completed = sum(item.get("status") == "completed" for item in items)
    status = "completed" if completed == len(records) and records else (
        "partial" if completed else "no_predictions"
    )
    return _summarize_configuration(name, status, items)


_GEMINI_PROMPT = """Extract these values from the attached tender PDF. Source text may be English or Hindi.
Return only JSON with numeric-or-null emd_amount, numeric-or-null turnover_threshold,
integer-or-null min_experience_years, string-or-null required_state, and string-or-null
submission_deadline. Translate Hindi values, normalize INR amounts to integer rupees,
and do not infer missing values."""


def _run_gemini_configuration(
    records: List[Dict[str, Any]],
    pdf_dir: Path,
    model_name: str,
) -> Dict[str, Any]:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY before enabling the Gemini baseline.")
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "Gemini baseline requires the optional package: python -m pip install google-genai"
        ) from exc

    client = genai.Client(api_key=api_key)
    # Gemini 3.8 Flash: use thinking_level="LOW" (thinking_budget is deprecated)
    # so each structured extraction call completes in ~2–5 s. Inline PDF bytes
    # are used instead of the Files API: small files (< 20 MB) avoid the
    # upload/ACTIVE-state polling that can stall the request indefinitely.
    try:
        from google.genai import types as _genai_types
        _gen_config = _genai_types.GenerateContentConfig(
            response_mime_type="application/json",
            thinking_config=_genai_types.ThinkingConfig(thinking_level="LOW"),
        )
    except (ImportError, AttributeError, TypeError):
        _gen_config = {"response_mime_type": "application/json"}

    _MAX_ATTEMPTS = 4
    _RETRYABLE_MARKERS = ("503", "UNAVAILABLE", "overloaded", "high demand", "429", "RESOURCE_EXHAUSTED")

    def _generate_with_retry(contents, tender_id):
        last_exc = None
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=_gen_config,
                )
            except Exception as exc:
                last_exc = exc
                message = str(exc)
                if attempt < _MAX_ATTEMPTS and any(
                    marker in message for marker in _RETRYABLE_MARKERS
                ):
                    delay = min(2.0 * attempt, 8.0)
                    LOGGER.warning(
                        "Transient Gemini error on %s (attempt %d/%d); retrying in %.0fs: %s",
                        tender_id, attempt, _MAX_ATTEMPTS, delay, message[:160],
                    )
                    time.sleep(delay)
                    continue
                raise
        raise last_exc

    items = []
    for record in records:
        pdf_name = record.get("pdf")
        if not pdf_name:
            items.append({
                "tender_id": record["id"],
                "status": "pdf_not_named",
                "expected": record["ground_truth"],
            })
            continue
        pdf_path = pdf_dir / pdf_name
        if not pdf_path.is_file():
            items.append({
                "tender_id": record["id"],
                "pdf": record["pdf"],
                "status": "pdf_missing",
                "expected": record["ground_truth"],
            })
            continue
        document_type = record.get("document_type", "unknown")
        if document_type == "unknown":
            try:
                document_type = _classify_pdf(pdf_path)
            except Exception as exc:
                LOGGER.warning("Could not classify %s: %s", pdf_path.name, exc)
        started = time.perf_counter()
        try:
            from google.genai import types as _genai_types
            pdf_bytes = pdf_path.read_bytes()
            pdf_part = _genai_types.Part.from_bytes(
                data=pdf_bytes, mime_type="application/pdf"
            )
            response = _generate_with_retry(
                [pdf_part, _GEMINI_PROMPT], record["id"]
            )
            response_data = json.loads(response.text or "")
            normalized = {
                "emd_amount": parse_inr_amount(response_data.get("emd_amount")),
                "turnover_threshold": parse_inr_amount(
                    response_data.get("turnover_threshold")
                ),
                "min_experience_years": response_data.get("min_experience_years"),
                "required_state": [response_data.get("required_state")]
                if response_data.get("required_state")
                else [],
                "submission_deadline": response_data.get("submission_deadline"),
            }
            items.append({
                "tender_id": record["id"],
                "pdf": record["pdf"],
                "document_type": document_type,
                "status": "completed",
                "latency_seconds": time.perf_counter() - started,
                "stage_latencies_seconds": {},
                "expected": record["ground_truth"],
                "prediction": normalized,
            })
        except Exception as exc:
            LOGGER.exception("%s failed on %s", GEMINI_CONFIG, pdf_path.name)
            items.append({
                "tender_id": record["id"],
                "pdf": record["pdf"],
                "document_type": document_type,
                "status": "error",
                "error": str(exc),
                "latency_seconds": time.perf_counter() - started,
                "expected": record["ground_truth"],
            })

    completed = sum(item.get("status") == "completed" for item in items)
    status = "completed" if completed == len(records) and records else (
        "partial" if completed else "no_predictions"
    )
    return _summarize_configuration(GEMINI_CONFIG, status, items)


def _format_metric(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def render_markdown_table(configurations: List[Dict[str, Any]]) -> str:
    headers = (
        "Configuration", "Status", "PDFs", "EMD", "Turnover", "Experience",
        "State", "Deadline", "Digital field accuracy", "Scanned field accuracy",
        "p50 seconds", "p95 seconds",
    )
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for result in configurations:
        metrics = result.get("field_accuracy", {})
        digital = result.get("ocr_accuracy_split", {}).get("digital", {}).get("field_accuracy", {})
        scanned = result.get("ocr_accuracy_split", {}).get("scanned", {}).get("field_accuracy", {})
        latency = result.get("end_to_end_latency_seconds", {})
        fields = [
            result["name"],
            result.get("status", "not_run"),
            str(result.get("sample_count", 0)),
            *(
                _format_metric(metrics.get(field, {}).get("accuracy"))
                for field in FIELDS
            ),
            _format_metric(_mean_field_accuracy(digital)),
            _format_metric(_mean_field_accuracy(scanned)),
            _format_seconds(latency.get("p50_seconds")),
            _format_seconds(latency.get("p95_seconds")),
        ]
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines)


def _mean_field_accuracy(metrics: Dict[str, Any]) -> Optional[float]:
    values = [
        entry["accuracy"]
        for entry in metrics.values()
        if entry.get("accuracy") is not None
    ]
    return statistics.mean(values) if values else None


def _format_seconds(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _empty_result(name: str, status: str) -> Dict[str, Any]:
    return _summarize_configuration(name, status, [])


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Validate annotations and report formatting without running models.")
    parser.add_argument("--include-gemini", action="store_true", help="Upload PDFs to Gemini for the optional cloud baseline.")
    parser.add_argument(
        "--ids",
        help="Comma-separated tender IDs or PDF filenames to evaluate (default: all labeled tenders).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Evaluate only the first N selected tenders.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=[name for name, _ in LOCAL_CONFIGS],
        help="Run only the selected local model configuration(s).",
    )
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GROUND_TRUTH)
    parser.add_argument("--pdf-dir", type=Path, default=DEFAULT_PDF_DIR)
    parser.add_argument("--output-json", type=Path, default=Path(__file__).with_name("results.json"))
    parser.add_argument("--output-markdown", type=Path, default=Path(__file__).with_name("results.md"))
    parser.add_argument("--gemini-model", default=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"))
    args = parser.parse_args(argv)

    dataset = load_ground_truth(args.ground_truth)
    all_records = labeled_records(dataset)
    try:
        records = select_records(all_records, args.ids, args.limit)
    except ValueError as exc:
        parser.error(str(exc))
    selected_models = [
        (name, model_path)
        for name, model_path in LOCAL_CONFIGS
        if args.models is None or name in args.models
    ]
    available = [
        record for record in records
        if record.get("pdf") and (args.pdf_dir / record["pdf"]).is_file()
    ]
    print(
        f"Ground truth valid: {len(dataset['tenders'])} tenders, "
        f"{len(all_records)} annotated, {len(dataset['tenders']) - len(all_records)} pending."
    )
    print(f"Selected tenders: {len(records)}. Labeled PDFs available: {len(available)}.")

    if args.dry_run:
        configurations = [
            _empty_result(name, "dry_run")
            for name, _ in selected_models
        ]
        configurations.append(_empty_result(GEMINI_CONFIG, "dry_run"))
        print("\nDry run: no local model was loaded and no file was sent to Gemini.")
        print(render_markdown_table(configurations))
        return 0

    if args.include_gemini and not os.getenv("GEMINI_API_KEY"):
        parser.error("--include-gemini requires GEMINI_API_KEY.")

    configurations = []
    for name, model_path in selected_models:
        configurations.append(
            _run_local_configuration(name, model_path, records, args.pdf_dir)
        )
    if args.include_gemini:
        try:
            configurations.append(
                _run_gemini_configuration(records, args.pdf_dir, args.gemini_model)
            )
        except RuntimeError as exc:
            configurations.append(_empty_result(GEMINI_CONFIG, f"unavailable: {exc}"))
    else:
        configurations.append(_empty_result(GEMINI_CONFIG, "not_requested"))

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "ground_truth_path": str(args.ground_truth),
        "pdf_directory": str(args.pdf_dir),
        "labeled_record_count": len(all_records),
        "selected_record_count": len(records),
        "selected_tender_ids": [record["id"] for record in records],
        "available_pdf_count": len(available),
        "configurations": configurations,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    markdown = (
        "# Tender extraction benchmark\n\n"
        f"Ground-truth records: {len(records)}. PDFs found: {len(available)}.\n\n"
        "Scoring normalizes INR values and deadline date/time formats, compares experience as "
        "integers, and accepts a state name as a whole-word match. Accuracy uses non-null "
        "ground-truth fields from completed PDFs. Digital/scanned classification uses selectable "
        "text and image coverage in the PDF. Gemini runs only when explicitly enabled; selected "
        "PDFs are uploaded to the configured Gemini model.\n\n"
        + render_markdown_table(configurations)
        + "\n"
    )
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.write_text(markdown, encoding="utf-8")
    print(render_markdown_table(configurations))
    print(f"\nJSON results: {args.output_json}")
    print(f"Markdown results: {args.output_markdown}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    raise SystemExit(main())
