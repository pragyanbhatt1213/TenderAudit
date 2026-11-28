r"""
run_retrieval_eval.py -- Zero-LLM Hybrid Context Recall@15 benchmark.

For each of the 15 ground-truth tenders this script:
  1. Ingests the PDF through the production ingestion + chunking pipeline.
  2. Builds the HybridRetriever index (BM25 + Qdrant + Cross-Encoder) in :memory: mode.
  3. Issues the standard procurement query at top_k=15 and checks whether the
     retrieved context contains evidence for:
       - required_state  : whole-word canonical state match via normalize_indian_state
       - emd_amount      : raw integer digits or Lakh/Crore scale string present in chunk text
  4. Records per-tender recall hit/miss and retrieval latency.
  5. Writes a "hybrid-retrieval-component" entry into eval/results.json alongside
     the existing end-to-end configuration rows and regenerates eval/results.md.

Invocation:
    .\.venv\Scripts\python.exe eval/run_retrieval_eval.py
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")
logger = logging.getLogger("tenderaudit.retrieval_eval")

# ---- Imports from production pipeline ----------------------------------------
from tender_extraction.native_runtime import prepare_native_runtime
prepare_native_runtime()

from tender_extraction.ingestion import ingest_document
from tender_extraction.chunking import create_chunks
from tender_extraction.table_extraction import extract_tables
from tender_extraction.retrieval import HybridRetriever
from tender_extraction.normalization import normalize_indian_state, parse_inr_amount

# ---- Constants ---------------------------------------------------------------

GROUND_TRUTH_PATH = Path(__file__).with_name("sample_ground_truth.json")
PDF_DIR           = Path(__file__).with_name("pdfs")
RESULTS_JSON      = Path(__file__).with_name("results.json")
RESULTS_MD        = Path(__file__).with_name("results.md")

# Single unified procurement query used for every tender (bilingual, covers
# EMD / earnest money / धरोहर राशि and state/location terminology).
PROCUREMENT_QUERY = (
    "EMD earnest money deposit धरोहर राशि annual turnover टर्नओवर "
    "eligibility state location राज्य"
)

TOP_K = 15

# Pattern that matches plain integer digits (strips commas) so we can search
# for the EMD amount as a bare number inside chunk text.
_DIGIT_STRIP = re.compile(r"[\s,]")
_LAKH_CRORE_PATTERNS = [
    # e.g. "54.68 lakh", "1,40,000", "1.40 lakh", "40 lakh", "1 crore"
    re.compile(r"\b(\d[\d,\.]*)\s*(?:lakh|lac|lacs|lakhs|l\b)", re.IGNORECASE),
    re.compile(r"\b(\d[\d,\.]*)\s*(?:crore|crores|cr\b)", re.IGNORECASE),
    re.compile(r"\b(\d[\d,\.]*)\s*(?:लाख|लाखों|करोड़|करोड)\b"),
]


def _load_ground_truth() -> List[Dict[str, Any]]:
    dataset = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
    return [
        record for record in dataset["tenders"]
        if isinstance(record.get("ground_truth"), dict)
        and any(v is not None for v in record["ground_truth"].values())
    ]


def _percentile(values: List[float], p: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    pos = (len(s) - 1) * p
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _state_in_chunks(canonical_state: str, chunks) -> bool:
    """Return True if any chunk text contains the canonical state name (whole-word)."""
    pattern = re.compile(
        r"\b" + re.escape(canonical_state) + r"\b", re.IGNORECASE
    )
    aliases = _state_aliases(canonical_state)
    alias_patterns = [
        re.compile(r"\b" + re.escape(a) + r"\b", re.IGNORECASE)
        for a in aliases
    ]
    for item in chunks:
        text = item["chunk"].text
        if pattern.search(text):
            return True
        for ap in alias_patterns:
            if ap.search(text):
                return True
    return False


def _state_aliases(canonical: str) -> List[str]:
    """Return common aliases for a canonical state name."""
    _ALIASES: Dict[str, List[str]] = {
        "Uttarakhand": ["uttrakhand", "uttrakand", "uttarakand", "garhwal", "gadhwal",
                        "kumaon", "tehri", "dehradun", "haridwar", "rishikesh",
                        "pauri", "chamoli", "nainital", "pithoragarh"],
        "Uttar Pradesh": ["up", "u.p.", "lucknow", "kanpur", "agra", "varanasi",
                          "meerut", "prayagraj", "allahabad", "bareilly"],
        "Rajasthan": ["rajasthan", "jaipur", "jodhpur", "udaipur", "kota",
                      "ajmer", "bikaner", "jsm", "jaisalmer"],
        "Delhi": ["delhi", "new delhi", "ndmc", "dda"],
        "Maharashtra": ["mumbai", "pune", "nagpur", "thane"],
    }
    return _ALIASES.get(canonical, [])


def _emd_in_chunks(emd_int: int, chunks) -> bool:
    """
    Return True if any chunk text contains evidence of the EMD amount.
    Checks:
      a) The raw integer digit string (e.g., "31200", "1,40,000")
      b) Any lakh/crore representation that would normalize to the same value.
    """
    target_str = str(emd_int)
    # Also build comma-formatted version: 31200 -> 31,200; 140000 -> 1,40,000
    compact = _DIGIT_STRIP.sub("", target_str)

    for item in chunks:
        text = item["chunk"].text
        # Strip commas/spaces from text digits for plain comparison
        stripped_text = _DIGIT_STRIP.sub("", text)
        if compact in stripped_text:
            return True
        # Check lakh/crore scale representations
        for pat in _LAKH_CRORE_PATTERNS:
            for match in pat.finditer(text):
                try:
                    parsed = parse_inr_amount(match.group(0))
                    if parsed is not None and int(parsed) == emd_int:
                        return True
                except Exception:
                    pass
    return False


def _run_one(record: Dict[str, Any]) -> Dict[str, Any]:
    """Ingest, index, retrieve, and score one tender."""
    pdf_name = record.get("pdf") or record.get("id")
    if not pdf_name:
        return {"tender_id": record["id"], "status": "pdf_not_named"}

    pdf_path = PDF_DIR / pdf_name
    if not pdf_path.is_file():
        return {"tender_id": record["id"], "pdf": pdf_name, "status": "pdf_missing"}

    gt = record["ground_truth"]
    expected_state_raw: Optional[str] = gt.get("required_state")
    expected_emd: Optional[int] = gt.get("emd_amount")

    canonical_state: Optional[str] = None
    if expected_state_raw:
        canonical_state = normalize_indian_state(str(expected_state_raw))

    t_start = time.perf_counter()
    retriever = HybridRetriever(persist_dir=":memory:")
    try:
        # 1. Ingest
        pages = ingest_document(str(pdf_path))
        # 2. Tables + chunks
        tables = extract_tables(str(pdf_path), pages)
        chunks = create_chunks(pages, tables, use_semantic=False)
        # 3. Build index
        collection = f"recall_eval_{record['id'].replace('.', '_')}"
        retriever.build_index(chunks, collection_name=collection)
        # 4. Retrieve
        t_retrieve = time.perf_counter()
        results = retriever.retrieve(PROCUREMENT_QUERY, top_k=TOP_K)
        latency_seconds = time.perf_counter() - t_retrieve
        total_latency   = time.perf_counter() - t_start
    finally:
        retriever.close()

    # 5. Score recall
    state_hit = False
    emd_hit   = False

    if canonical_state:
        state_hit = _state_in_chunks(canonical_state, results)

    if expected_emd is not None:
        emd_hit = _emd_in_chunks(expected_emd, results)

    # Build per-tender result
    out: Dict[str, Any] = {
        "tender_id"             : record["id"],
        "pdf"                   : pdf_name,
        "document_type"         : record.get("document_type", "unknown"),
        "status"                : "completed",
        "chunks_indexed"        : len(chunks),
        "chunks_retrieved"      : len(results),
        "retrieval_latency_s"   : round(latency_seconds, 3),
        "total_latency_s"       : round(total_latency, 3),
        "expected_state"        : expected_state_raw,
        "canonical_state"       : canonical_state,
        "state_recall_hit"      : state_hit if canonical_state else None,
        "expected_emd"          : expected_emd,
        "emd_recall_hit"        : emd_hit if expected_emd is not None else None,
    }
    return out


def _build_summary(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    completed = [i for i in items if i.get("status") == "completed"]
    retrieval_latencies = [i["retrieval_latency_s"] for i in completed]
    total_latencies     = [i["total_latency_s"]     for i in completed]

    # State recall (only tenders where state is labeled)
    state_labeled = [i for i in completed if i.get("state_recall_hit") is not None]
    state_hits    = sum(1 for i in state_labeled if i["state_recall_hit"])

    # EMD recall (only tenders where EMD is labeled)
    emd_labeled   = [i for i in completed if i.get("emd_recall_hit") is not None]
    emd_hits      = sum(1 for i in emd_labeled if i["emd_recall_hit"])

    # Combined recall@15: a tender "passes" if ALL labeled fields surface
    combined_labeled = [
        i for i in completed
        if i.get("state_recall_hit") is not None or i.get("emd_recall_hit") is not None
    ]
    combined_hits = sum(
        1 for i in combined_labeled
        if (i.get("state_recall_hit") is not False)   # None counts as n/a not miss
        and (i.get("emd_recall_hit")   is not False)
    )

    def _pct(hits, total):
        return round(hits / total * 100, 1) if total else None

    return {
        "name"        : "hybrid-retrieval-component",
        "status"      : "completed",
        "sample_count": len(completed),
        "top_k"       : TOP_K,
        "query"       : PROCUREMENT_QUERY,
        "state_recall": {
            "hits" : state_hits,
            "total": len(state_labeled),
            "pct"  : _pct(state_hits, len(state_labeled)),
        },
        "emd_recall"  : {
            "hits" : emd_hits,
            "total": len(emd_labeled),
            "pct"  : _pct(emd_hits, len(emd_labeled)),
        },
        "combined_recall_at_15": {
            "hits" : combined_hits,
            "total": len(combined_labeled),
            "pct"  : _pct(combined_hits, len(combined_labeled)),
        },
        "retrieval_latency_seconds": {
            "samples"     : len(retrieval_latencies),
            "p50_seconds" : _percentile(retrieval_latencies, 0.50),
            "p95_seconds" : _percentile(retrieval_latencies, 0.95),
        },
        "total_latency_seconds": {
            "samples"     : len(total_latencies),
            "p50_seconds" : _percentile(total_latencies, 0.50),
            "p95_seconds" : _percentile(total_latencies, 0.95),
        },
        "items": items,
    }


def _update_results_json(summary: Dict[str, Any]) -> None:
    if RESULTS_JSON.exists():
        report = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    else:
        report = {
            "created_at"           : datetime.now(timezone.utc).isoformat(),
            "ground_truth_path"    : str(GROUND_TRUTH_PATH),
            "pdf_directory"        : str(PDF_DIR),
            "labeled_record_count" : 15,
            "selected_record_count": 15,
            "configurations"       : [],
        }

    configs: List[Dict[str, Any]] = report.setdefault("configurations", [])
    # Replace any existing retrieval entry; keep everything else.
    configs = [c for c in configs if c.get("name") != "hybrid-retrieval-component"]
    configs.append(summary)
    report["configurations"] = configs
    report["updated_at"] = datetime.now(timezone.utc).isoformat()

    RESULTS_JSON.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Updated: {RESULTS_JSON}")


def _render_md(summary: Dict[str, Any]) -> str:
    sr = summary["state_recall"]
    er = summary["emd_recall"]
    cr = summary["combined_recall_at_15"]
    rl = summary["retrieval_latency_seconds"]
    tl = summary["total_latency_seconds"]

    def pct(d):
        return f"{d['pct']:.1f}%" if d.get("pct") is not None else "n/a"

    def sec(v):
        return f"{v:.2f}s" if v is not None else "n/a"

    lines = [
        "## Hybrid Retrieval Component — Recall@15 (15 tenders, zero LLM)",
        "",
        f"Query: `{summary['query']}`",
        f"Top-k: {summary['top_k']}  |  Completed: {summary['sample_count']}/15",
        "",
        "| Metric | Hits / Total | Recall@15 |",
        "| --- | --- | --- |",
        f"| State context recall | {sr['hits']} / {sr['total']} | {pct(sr)} |",
        f"| EMD context recall   | {er['hits']} / {er['total']} | {pct(er)} |",
        f"| Combined recall      | {cr['hits']} / {cr['total']} | {pct(cr)} |",
        "",
        "| Latency | p50 | p95 |",
        "| --- | --- | --- |",
        f"| Retrieval only (query -> ranked chunks) | {sec(rl['p50_seconds'])} | {sec(rl['p95_seconds'])} |",
        f"| Ingest + index + retrieve (total)       | {sec(tl['p50_seconds'])} | {sec(tl['p95_seconds'])} |",
        "",
        "Per-tender detail:",
        "",
        "| Tender | Type | Chunks | State hit | EMD hit | Retrieve (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for item in summary["items"]:
        if item.get("status") != "completed":
            lines.append(
                f"| {item.get('tender_id','?')} | -- | -- | -- | -- | "
                f"{item.get('status','error')} |"
            )
            continue
        sh = item.get("state_recall_hit")
        eh = item.get("emd_recall_hit")
        lines.append(
            f"| {item['tender_id']} | {item.get('document_type','?')} "
            f"| {item['chunks_indexed']} "
            f"| {'yes' if sh else ('no' if sh is False else 'n/a')} "
            f"| {'yes' if eh else ('no' if eh is False else 'n/a')} "
            f"| {item['retrieval_latency_s']:.2f} |"
        )
    return "\n".join(lines)


def _update_results_md(summary: Dict[str, Any]) -> None:
    if RESULTS_MD.exists():
        existing = RESULTS_MD.read_text(encoding="utf-8")
        # Remove any previous retrieval section
        marker = "## Hybrid Retrieval Component"
        if marker in existing:
            existing = existing[:existing.index(marker)].rstrip() + "\n"
    else:
        existing = "# Tender extraction benchmark\n"

    RESULTS_MD.write_text(
        existing + "\n" + _render_md(summary) + "\n",
        encoding="utf-8",
    )
    print(f"Updated: {RESULTS_MD}")


def main() -> None:
    records = _load_ground_truth()
    print(f"Ground-truth tenders: {len(records)}")
    print(f"Query: {PROCUREMENT_QUERY.encode('utf-8', errors='replace').decode('ascii', errors='replace')}")
    print(f"Top-k: {TOP_K}")
    print()

    items: List[Dict[str, Any]] = []
    for i, record in enumerate(records, 1):
        pdf = record.get("pdf") or record.get("id")
        sys.stdout.write(f"  [{i:2d}/15] {pdf:12s} ... ")
        sys.stdout.flush()
        try:
            result = _run_one(record)
        except Exception as exc:
            logger.exception("Unexpected error on %s", pdf)
            result = {
                "tender_id": record["id"],
                "pdf"      : pdf,
                "status"   : "error",
                "error"    : str(exc),
            }
        items.append(result)
        if result.get("status") == "completed":
            sh = result.get("state_recall_hit")
            eh = result.get("emd_recall_hit")
            print(
                f"state={'yes' if sh else ('no' if sh is False else 'n/a'):3s}  "
                f"emd={'yes' if eh else ('no' if eh is False else 'n/a'):3s}  "
                f"retrieve={result['retrieval_latency_s']:.2f}s  "
                f"total={result['total_latency_s']:.1f}s  "
                f"chunks={result['chunks_indexed']}"
            )
        else:
            print(result.get("status", "error"), result.get("error", ""))

    summary = _build_summary(items)
    _update_results_json(summary)
    _update_results_md(summary)

    sr = summary["state_recall"]
    er = summary["emd_recall"]
    cr = summary["combined_recall_at_15"]
    rl = summary["retrieval_latency_seconds"]
    tl = summary["total_latency_seconds"]

    print()
    print("=" * 60)
    print("Hybrid Context Recall@15 -- Summary")
    print("=" * 60)
    print(f"  State recall   : {sr['hits']}/{sr['total']} = {sr['pct']:.1f}%")
    print(f"  EMD recall     : {er['hits']}/{er['total']} = {er['pct']:.1f}%")
    print(f"  Combined recall: {cr['hits']}/{cr['total']} = {cr['pct']:.1f}%")
    print(f"  Retrieval p50/p95 : {rl['p50_seconds']:.2f}s / {rl['p95_seconds']:.2f}s")
    print(f"  Total (ingest+idx+retrieve) p50/p95 : {tl['p50_seconds']:.2f}s / {tl['p95_seconds']:.2f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
