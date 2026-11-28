"""Reusable golden-set metrics for extraction and hard-gate outputs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from tender_extraction.normalization import normalize_bilingual_text

EVALUATED_SECTIONS = (
    "metadata",
    "emd_and_exemptions",
    "eligibility_criteria",
    "boq_items",
    "technical_specifications",
)
LATENCY_STAGES = (
    "ingestion_ocr",
    "chunking_retrieval",
    "extraction",
    "validation",
)
_IGNORED_FIELDS = {"source", "bbox", "stage_latencies_seconds", "accuracy_score"}


def _canonical(value: Any) -> str:
    if isinstance(value, str):
        return " ".join(normalize_bilingual_text(value).casefold().split())
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _list_identity(item: Dict[str, Any], index: int) -> str:
    for key in ("component", "item_name", "clause_title", "location_name", "city"):
        value = item.get(key)
        if value not in (None, ""):
            return f"{key}={_canonical(value)}"
    return f"index={index}"


def _flatten_fields(value: Any, path: str = "") -> set[Tuple[str, str]]:
    fields: set[Tuple[str, str]] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if key in _IGNORED_FIELDS:
                continue
            child_path = f"{path}.{key}" if path else key
            fields.update(_flatten_fields(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            if isinstance(child, dict):
                identity = _list_identity(child, index)
                fields.update(_flatten_fields(child, f"{path}[{identity}]"))
            elif child is not None and child != "":
                fields.add((path, _canonical(child)))
    elif value is not None and value != "" and value != "NOT_FOUND":
        fields.add((path, _canonical(value)))
    return fields


def _prf(expected: set, actual: set) -> Dict[str, float]:
    true_positive = len(expected & actual)
    precision = true_positive / len(actual) if actual else float(not expected)
    recall = true_positive / len(expected) if expected else float(not actual)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _field_metrics(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    per_section: Dict[str, Dict[str, float]] = {}
    for section in EVALUATED_SECTIONS:
        expected: set = set()
        actual: set = set()
        for sample in samples:
            expected.update(_flatten_fields((sample["ground_truth"] or {}).get(section), section))
            actual.update(_flatten_fields((sample["prediction"] or {}).get(section), section))
        per_section[section] = _prf(expected, actual)
    macro = {
        metric: sum(section[metric] for section in per_section.values()) / len(per_section)
        for metric in ("precision", "recall", "f1")
    }
    return {"macro": macro, "per_section": per_section}


def _source_texts(value: Any) -> Iterable[str]:
    if isinstance(value, dict):
        source = value.get("source")
        if isinstance(source, dict):
            text = source.get("exact_text") or source.get("quote") or source.get("text")
            if isinstance(text, str) and text.strip() and text != "NOT_FOUND":
                yield text
        for child in value.values():
            yield from _source_texts(child)
    elif isinstance(value, list):
        for child in value:
            yield from _source_texts(child)


def _chunk_texts(chunks: Any) -> List[str]:
    texts = []
    for chunk in chunks or []:
        if isinstance(chunk, str):
            texts.append(chunk)
        elif isinstance(chunk, dict):
            text = chunk.get("text")
            nested = chunk.get("chunk")
            if not isinstance(text, str) and isinstance(nested, dict):
                text = nested.get("text")
            if isinstance(text, str):
                texts.append(text)
    return texts


def _grounding_metrics(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    verified = 0
    total = 0
    for sample in samples:
        chunks = [
            " ".join(normalize_bilingual_text(text).casefold().split())
            for text in _chunk_texts(sample.get("source_chunks"))
        ]
        for citation in _source_texts(sample.get("prediction") or {}):
            total += 1
            normalized = " ".join(normalize_bilingual_text(citation).casefold().split())
            if normalized and any(normalized in chunk for chunk in chunks):
                verified += 1
    return {
        "verified": verified,
        "total": total,
        "pass_rate": verified / total if total else 0.0,
    }


def _decision(result: Dict[str, Any]) -> Optional[str]:
    value = result.get("eligibility_status")
    if value is None and isinstance(result.get("hard_gates"), dict):
        value = result["hard_gates"].get("eligibility_status")
    normalized = str(value or "").upper()
    return normalized if normalized in {"ELIGIBLE", "DISQUALIFIED"} else None


def _hard_gate_metrics(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    labels = ("ELIGIBLE", "DISQUALIFIED")
    confusion = {label: {"tp": 0, "fp": 0, "fn": 0} for label in labels}
    correct = 0
    total = 0
    for sample in samples:
        truth = _decision(sample["ground_truth"] or {})
        predicted = _decision(sample["prediction"] or {})
        if truth is None or predicted is None:
            continue
        total += 1
        correct += int(truth == predicted)
        for label in labels:
            if predicted == label and truth == label:
                confusion[label]["tp"] += 1
            elif predicted == label:
                confusion[label]["fp"] += 1
            elif truth == label:
                confusion[label]["fn"] += 1
    per_class = {}
    for label, counts in confusion.items():
        precision = counts["tp"] / (counts["tp"] + counts["fp"]) if counts["tp"] + counts["fp"] else 0.0
        recall = counts["tp"] / (counts["tp"] + counts["fn"]) if counts["tp"] + counts["fn"] else 0.0
        per_class[label] = {"precision": precision, "recall": recall}
    return {
        "accuracy": correct / total if total else 0.0,
        "total": total,
        "per_class": per_class,
    }


def _latency_metrics(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    values: Dict[str, List[float]] = {stage: [] for stage in LATENCY_STAGES}
    for sample in samples:
        latencies = (sample.get("prediction") or {}).get("stage_latencies_seconds") or {}
        for stage in LATENCY_STAGES:
            value = latencies.get(stage)
            if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
                values[stage].append(float(value))
    return {
        stage: {
            "average_seconds": sum(times) / len(times) if times else None,
            "samples": len(times),
        }
        for stage, times in values.items()
    }


def evaluate_samples(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Evaluate in-memory prediction/ground-truth records deterministically."""
    return {
        "sample_count": len(samples),
        "field_extraction_f1": _field_metrics(samples),
        "grounding": _grounding_metrics(samples),
        "hard_gate_eligibility": _hard_gate_metrics(samples),
        "latency_seconds": _latency_metrics(samples),
    }


def _load_samples(dataset: Path) -> List[Dict[str, Any]]:
    if not dataset.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset}")
    expected_dir = dataset / "ground_truth"
    prediction_dir = dataset / "outputs"
    if expected_dir.is_dir() and prediction_dir.is_dir():
        samples = []
        for expected_path in sorted(expected_dir.glob("*.json")):
            prediction_path = prediction_dir / expected_path.name
            if prediction_path.is_file():
                samples.append({
                    "ground_truth": json.loads(expected_path.read_text(encoding="utf-8")),
                    "prediction": json.loads(prediction_path.read_text(encoding="utf-8")),
                    "source_chunks": [],
                })
        if samples:
            return samples

    samples = []
    for path in sorted(dataset.glob("*.json")):
        if path.name == "eval_report.json":
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(record, dict) and "ground_truth" in record and "prediction" in record:
            samples.append({
                "ground_truth": record["ground_truth"],
                "prediction": record["prediction"],
                "source_chunks": record.get("source_chunks", []),
            })
    if not samples:
        raise ValueError(
            "No evaluation pairs found. Use JSON records with 'ground_truth' and "
            "'prediction', or matching files in ground_truth/ and outputs/."
        )
    return samples


def _print_report(report: Dict[str, Any]) -> None:
    print(f"Golden evaluation — {report['sample_count']} sample(s)")
    print("\nField extraction")
    print(f"{'Section':32} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    for section, metrics in report["field_extraction_f1"]["per_section"].items():
        print(f"{section:32} {metrics['precision']:10.3f} {metrics['recall']:10.3f} {metrics['f1']:10.3f}")
    macro = report["field_extraction_f1"]["macro"]
    print(f"{'Macro':32} {macro['precision']:10.3f} {macro['recall']:10.3f} {macro['f1']:10.3f}")
    grounding = report["grounding"]
    gates = report["hard_gate_eligibility"]
    print(f"\nGrounding pass rate: {grounding['pass_rate']:.3f} ({grounding['verified']}/{grounding['total']})")
    print(f"Hard-gate accuracy: {gates['accuracy']:.3f} ({gates['total']} labeled samples)")
    print("\nAverage stage latency")
    for stage, metrics in report["latency_seconds"].items():
        average = metrics["average_seconds"]
        print(f"{stage:24} {'n/a' if average is None else f'{average:.3f}s'}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset/golden"))
    parser.add_argument("--report", type=Path, default=Path("eval_report.json"))
    args = parser.parse_args(argv)
    samples = _load_samples(args.dataset)
    report = evaluate_samples(samples)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _print_report(report)
    print(f"\nMachine-readable report: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
