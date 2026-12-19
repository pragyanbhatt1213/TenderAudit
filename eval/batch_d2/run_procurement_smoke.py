"""Run one bounded synthetic compact-procurement smoke test with local Qwen."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    os.environ.update(
        LLM_PROVIDER="local_gpu",
        LLM_TIMEOUT_SECONDS="120",
        LLM_MODEL_PATH=str(ROOT / "models" / "qwen2.5-3b-instruct-q4_k_m.gguf"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHON_DOTENV_DISABLED="1",
        OMP_THREAD_LIMIT="1",
    )
    sys.path.insert(0, str(ROOT))
    from tender_extraction import extraction
    from tender_extraction.schemas import Chunk, ChunkMetadata

    chunk = Chunk(
        chunk_id="C01",
        text=(
            "For the synthetic tender, EMD is required. "
            "The EMD amount is INR 200000 and must be submitted with the bid."
        ),
        metadata=ChunkMetadata(page=1, section="Procurement"),
    )
    hit = {"chunk": chunk, "score": 1.0}
    backend = extraction.resolve_llm_backend(require_credentials=False)
    started = time.perf_counter()
    result = extraction.extract_procurement_details([hit], "Synthetic procurement smoke")
    elapsed = time.perf_counter() - started
    emd = result.get("emd_and_exemptions") or {}
    print(json.dumps({
        "backend": backend,
        "invoked": True,
        "seconds": round(elapsed, 3),
        "emd_required": emd.get("emd_required"),
        "emd_amount": emd.get("emd_amount"),
        "currency": emd.get("currency"),
        "source": emd.get("source"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
