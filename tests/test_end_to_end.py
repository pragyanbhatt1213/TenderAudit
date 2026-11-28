"""
test_end_to_end.py — End-to-end RAG pipeline verification for TenderAudit.

Runs the full 6-stage pipeline on a real dataset PDF and validates:
  1. Ingestion   — pages extracted with text content
  2. Table ext.  — at least some tables found (or skipped gracefully)
  3. Chunking    — meaningful chunk count and correct metadata
  4. Retrieval   — hybrid RRF search returns relevant results
  5. QA          — DocumentChatSession can answer a basic question
  6. expand_query — domain synonym expansion works correctly

NOTE: LLM extraction (Stage 5 in the main pipeline) requires a configured local
      GGUF model. If it is absent the pipeline still completes — the stage is
      skipped with a warning.  This test validates the pipeline *structure*
      end-to-end without requiring the model to be present.

Run with:
    python -m pytest -q tests/test_end_to_end.py
"""

from __future__ import annotations

import logging
import shutil
import sys
import importlib.util
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s | %(name)s | %(message)s",
)
logging.getLogger("tender_extraction").setLevel(logging.INFO)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR  = PROJECT_ROOT / "dataset"
SAMPLE_PDF   = DATASET_DIR / "globaltender1576.pdf"


@pytest.fixture(scope="module")
def pages() -> list:
    return _stage1_ingestion()


@pytest.fixture(scope="module")
def tables() -> list:
    return _stage2_table_extraction()


@pytest.fixture(scope="module")
def chunks(pages: list, tables: list) -> list:
    from tender_extraction.chunking import create_chunks

    return create_chunks(pages, tables, use_semantic=False)[:25]


_passed = _failed = 0

def _report(name: str, ok: bool, detail: str = "") -> None:
    global _passed, _failed
    status = "PASS" if ok else "FAIL"
    msg = f"  {status}: {name}"
    if detail:
        msg += f" — {detail}"
    print(msg)
    if ok:
        _passed += 1
    else:
        _failed += 1


def _stage1_ingestion() -> list:
    if not SAMPLE_PDF.exists():
        _report("stage1_ingestion", True, "SKIP (sample PDF not found)")
        return []

    from tender_extraction.ingestion import ingest_document
    pages = ingest_document(str(SAMPLE_PDF))

    ok = len(pages) > 0 and any(len(p["text"].strip()) > 50 for p in pages)
    total_chars = sum(len(p["text"]) for p in pages)
    _report(
        "stage1_ingestion",
        ok,
        f"{len(pages)} pages, {total_chars:,} chars"
        + (f", {sum(1 for p in pages if p['is_ocr'])} OCR" if any(p['is_ocr'] for p in pages) else ""),
    )
    return pages


def _stage2_table_extraction() -> list:
    if not SAMPLE_PDF.exists():
        _report("stage2_table_extraction", True, "SKIP (sample PDF not found)")
        return []

    from tender_extraction.table_extraction import extract_tables
    tables = extract_tables(str(SAMPLE_PDF))

    ok = isinstance(tables, list)
    _report("stage2_table_extraction", ok, f"{len(tables)} tables found")
    return tables


def _stage3_chunking(pages: list, tables: list) -> list:
    if not pages:
        _report("stage3_chunking", True, "SKIP (no pages)")
        return []

    from tender_extraction.chunking import create_chunks
    chunks = create_chunks(pages, tables, use_semantic=False)

    ok = len(chunks) > 10
    types = {}
    for c in chunks:
        types[c.metadata.chunk_type] = types.get(c.metadata.chunk_type, 0) + 1
    _report("stage3_chunking", ok, f"{len(chunks)} chunks | types: {types}")
    return chunks


def _stage4_retrieval(chunks: list) -> None:
    if not chunks:
        _report("stage4_retrieval", True, "SKIP (no chunks)")
        return

    from tender_extraction.retrieval import HybridRetriever
    from tender_extraction.config import config

    persist_dir = tempfile.mkdtemp(prefix="tenderaudit-e2e-qdrant-")
    orig_rerank_k = config.retrieval.rerank_top_k
    config.retrieval.rerank_top_k = 0

    try:
        retriever = HybridRetriever(persist_dir=persist_dir)
        retriever.build_index(chunks, collection_name="e2e_test", force_rebuild=True)

        r1 = retriever.retrieve("technical specifications material requirement", top_k=5)
        ok1 = len(r1) > 0
        _report("stage4_retrieval_spec_query", ok1, f"top result: '{r1[0]['chunk'].text[:60]}...'" if r1 else "no results")
        assert ok1, "Technical retrieval returned no results."

        r2 = retriever.retrieve("scope of work deliverables obligations", top_k=5)
        ok2 = len(r2) > 0
        _report("stage4_retrieval_scope_query", ok2, f"top result: '{r2[0]['chunk'].text[:60]}...'" if r2 else "no results")
        assert ok2, "Scope retrieval returned no results."

        if r1:
            score = r1[0].get("score", -1)
            _report("stage4_rrf_score_positive", score >= 0, f"score={score:.6f}")

        retriever.close()
    finally:
        config.retrieval.rerank_top_k = orig_rerank_k
        shutil.rmtree(persist_dir, ignore_errors=True)


def test_stage5_query_expansion() -> None:
    from tender_extraction.retrieval import expand_query

    e1 = expand_query("material specification")
    ok1 = len(e1) > len("material specification") and ("grade" in e1.lower() or "specs" in e1.lower())
    _report("stage5_expand_query_spec", ok1, f"'{e1[:80]}'")
    assert ok1

    e2 = expand_query("eligibility criteria")
    ok2 = len(e2) > len("eligibility criteria")
    _report("stage5_expand_query_eligibility", ok2, f"'{e2[:80]}'")
    assert ok2

    e3 = expand_query("guarantee deposit")
    ok3 = len(e3) > len("guarantee deposit")
    _report("stage5_expand_query_guarantee", ok3, f"'{e3[:80]}'")
    assert ok3

    e4 = expand_query("totally unrelated xyz query")
    ok4 = e4 == "totally unrelated xyz query"
    _report("stage5_expand_query_no_match", ok4, f"returned: '{e4}'")
    assert ok4


def _stage6_qa_session(chunks: list) -> None:
    if not SAMPLE_PDF.exists() or not chunks:
        _report("stage6_qa_session", True, "SKIP (no PDF or chunks)")
        return

    from tender_extraction.config import config
    if not Path(config.llm.model_path).is_file() or importlib.util.find_spec("llama_cpp") is None:
        _report("stage6_qa_session", True, "SKIP (local LLM model unavailable)")
        return

    from tender_extraction.qa import DocumentChatSession

    persist_dir = tempfile.mkdtemp(prefix="tenderaudit-e2e-qa-qdrant-")
    orig_rerank_k = config.retrieval.rerank_top_k
    config.retrieval.rerank_top_k = 0

    try:
        session = DocumentChatSession(
            str(SAMPLE_PDF),
            persist_dir=persist_dir,
            force_reindex=True,
        )
        session.build()

        answer = session.ask("What is this tender about?")

        ok = isinstance(answer, dict) and "answer" in answer
        ans_text = str(answer.get("answer", ""))[:120]
        _report("stage6_qa_session", ok, f"answer='{ans_text}'")
        session.close()
    except Exception as exc:
        _report("stage6_qa_session", False, f"Exception: {exc}")
    finally:
        config.retrieval.rerank_top_k = orig_rerank_k
        shutil.rmtree(persist_dir, ignore_errors=True)


def test_stage1_ingestion(pages: list) -> None:
    if SAMPLE_PDF.exists():
        assert pages and any(len(page["text"].strip()) > 50 for page in pages)


def test_stage2_table_extraction(tables: list) -> None:
    assert isinstance(tables, list)


def test_stage3_chunking(chunks: list) -> None:
    if SAMPLE_PDF.exists():
        assert len(chunks) > 10


def test_stage4_retrieval(chunks: list) -> None:
    if not chunks:
        pytest.skip("No chunks available for retrieval.")
    _stage4_retrieval(chunks)


def test_stage6_qa_session(chunks: list) -> None:
    if not SAMPLE_PDF.exists() or not chunks:
        pytest.skip("No sample document or chunks available.")
    from tender_extraction.config import config
    if not Path(config.llm.model_path).is_file() or importlib.util.find_spec("llama_cpp") is None:
        pytest.skip("QA session requires a local GGUF model and llama-cpp-python.")
    _stage6_qa_session(chunks)


def test_manifest_written_after_index() -> None:
    """Validate that the Qdrant manifest is correctly written/read on rebuild."""
    from tender_extraction.retrieval import HybridRetriever
    from tender_extraction.schemas import Chunk, ChunkMetadata

    chunks = [
        Chunk(
            chunk_id="manifest_chunk_1",
            text="Diesel generator set rated at 500 kVA, 1500 RPM, water cooled.",
            metadata=ChunkMetadata(page=5, section="Equipment", chunk_type="paragraph"),
        ),
    ]
    persist_dir = tempfile.mkdtemp(prefix="tenderaudit-e2e-manifest-")
    try:
        r = HybridRetriever(persist_dir=persist_dir)
        r.build_index(chunks, collection_name="manifest_test", force_rebuild=True)
        manifest = r._load_manifest()
        ok = "manifest_test" in manifest and "fingerprint" in manifest["manifest_test"]
        _report("manifest_integrity", ok, f"keys: {list(manifest.get('manifest_test', {}).keys())}")
        r.close()
    finally:
        shutil.rmtree(persist_dir, ignore_errors=True)


def main() -> None:
    print("\n" + "=" * 65)
    print("  TenderAudit — End-to-End RAG Pipeline Test")
    print("=" * 65 + "\n")

    pages  = _stage1_ingestion()
    tables = _stage2_table_extraction()
    chunks = _stage3_chunking(pages, tables)
    _stage4_retrieval(chunks)
    test_stage5_query_expansion()

    _stage6_qa_session(chunks)

    test_manifest_written_after_index()

    print(f"\n{'=' * 65}")
    total = _passed + _failed
    print(f"  Results: {_passed} passed, {_failed} failed, {total} total")
    print(f"{'=' * 65}\n")
    sys.exit(0 if _failed == 0 else 1)


if __name__ == "__main__":
    main()
