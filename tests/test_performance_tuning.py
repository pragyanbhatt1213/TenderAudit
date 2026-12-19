import sys
import threading
import time
from types import ModuleType, SimpleNamespace

import pytest

from tender_extraction import extraction
from tender_extraction import chunking
from tender_extraction.config import config
from tender_extraction.retrieval import HybridRetriever
from tender_extraction.schemas import Chunk, ChunkMetadata


def test_bounded_prompt_respects_input_token_budget():
    phrases = (
        "amber turbine pressure",
        "blue orchard voltage",
        "copper lattice flow",
        "delta marble thermal",
        "emerald gasket speed",
        "frosted cedar torque",
        "golden prism capacity",
        "harbor velvet tolerance",
        "indigo willow vibration",
        "juniper quartz rate",
    )
    chunks = [
        {
            "chunk": Chunk(
                chunk_id=f"chunk_{index}",
                text=f"Clause {index}: " + (f"{phrase} " * 120),
                metadata=ChunkMetadata(page=index + 1, section=f"Section {index}"),
            ),
            "score": 1.0 - index / 20,
        }
        for index, phrase in enumerate(phrases)
    ]

    prompt = extraction._build_bounded_prompt(
        chunks,
        lambda context: f"System instructions. Evidence:\n{context}",
        max_input_tokens=1800,
    )

    assert extraction._count_tokens(prompt) <= 1800
    assert "<tender_document" in prompt
    assert prompt.count("<tender_document") < len(chunks)


def test_long_documents_skip_semantic_embedding_by_default(monkeypatch):
    monkeypatch.setattr(
        chunking,
        "_semantic_split_text",
        lambda text: pytest.fail("semantic splitting ran for a long document"),
    )
    pages = [
        {
            "page": page,
            "text": f"Section {page}\nA concise procurement requirement.",
            "is_ocr": False,
        }
        for page in range(1, 12)
    ]

    chunks = chunking.create_chunks(pages)

    assert len(chunks) == 11


def test_embedding_model_change_invalidates_persisted_index(monkeypatch):
    chunk = Chunk(
        chunk_id="fingerprint_chunk",
        text="A stable chunk used to verify model-specific index fingerprints.",
        metadata=ChunkMetadata(page=1),
    )
    retriever = HybridRetriever(persist_dir=":memory:")
    try:
        original = retriever._fingerprint_chunks([chunk])
        monkeypatch.setattr(config.retrieval, "embedding_model", "alternate-model")
        changed = retriever._fingerprint_chunks([chunk])
    finally:
        retriever.close()

    assert changed != original


def test_long_document_table_index_is_capped_and_keeps_all_narrative(monkeypatch):
    from tender_extraction import retrieval

    table_chunks = [
        Chunk(
            chunk_id=f"table_row_{index}",
            text=f"[Table Headers]: Item | Amount\n[Row 1]: Ordinary row {index}",
            metadata=ChunkMetadata(chunk_type="table", page=31 + index % 90),
        )
        for index in range(450)
    ]
    summary_chunk = Chunk(
        chunk_id="summary_row",
        text="[Table Headers]: Particulars | Amount\n[Row 1]: Grand Total",
        metadata=ChunkMetadata(chunk_type="table", page=120),
    )
    narrative_chunks = [
        Chunk(
            chunk_id=f"narrative_{page}",
            text=f"OCR and narrative content from page {page}.",
            metadata=ChunkMetadata(chunk_type="image_ocr", page=page),
        )
        for page in (1, 120)
    ]
    embedding_model = SimpleNamespace(
        encode=lambda texts, **kwargs: retrieval.np.ones(
            (len(texts), 2), dtype="float32"
        )
    )
    monkeypatch.setattr(retrieval, "get_embedding_model", lambda: embedding_model)
    monkeypatch.setattr(retrieval, "get_embedding_dimension", lambda _model: 2)

    retriever = HybridRetriever(persist_dir=":memory:")
    try:
        retriever.build_index(
            [*table_chunks, summary_chunk, *narrative_chunks],
            collection_name="long_tender",
        )
        table_ids = {
            chunk.chunk_id for chunk in [*table_chunks, summary_chunk]
        }
        indexed_table_ids = {
            child["parent_id"]
            for child in retriever._child_chunks
            if child["parent_id"] in table_ids
        }
        indexed_parent_ids = {
            child["parent_id"] for child in retriever._child_chunks
        }
    finally:
        retriever.close()

    assert sum(child["parent_id"] in table_ids for child in retriever._child_chunks) == 400
    assert "summary_row" in indexed_table_ids
    assert {chunk.chunk_id for chunk in narrative_chunks} <= indexed_parent_ids


def test_model_initialization_retries_on_cpu_after_gpu_failure(monkeypatch, tmp_path):
    initialization_options = []

    class FakeLlama:
        def __init__(self, **options):
            initialization_options.append(options)
            if options["n_gpu_layers"] == -1:
                raise RuntimeError("GPU memory unavailable")

    llama_module = ModuleType("llama_cpp")
    setattr(llama_module, "Llama", FakeLlama)
    setattr(
        llama_module,
        "llama_cpp",
        SimpleNamespace(llama_supports_gpu_offload=lambda: True),
    )
    model_path = tmp_path / "fake-model.gguf"
    model_path.write_bytes(b"test")
    monkeypatch.setitem(sys.modules, "llama_cpp", llama_module)
    monkeypatch.setattr(extraction, "_llm_instance", None)
    monkeypatch.setattr(extraction, "_prepare_llama_dll_paths", lambda: None)
    monkeypatch.setattr(config.llm, "model_path", str(model_path))
    monkeypatch.setattr(config.llm, "n_gpu_layers", -1)

    model = extraction.load_model()

    assert isinstance(model, FakeLlama)
    assert [options["n_gpu_layers"] for options in initialization_options] == [-1, 0]
    assert initialization_options[0]["n_batch"] == 512


def test_llm_timeout_returns_without_waiting_for_generation_worker(monkeypatch):
    started = threading.Event()
    release = threading.Event()
    monkeypatch.setattr(config.llm, "timeout_seconds", 0.2)
    monkeypatch.setattr(config.llm, "max_retries", 1)

    def slow_model(prompt, **kwargs):
        started.set()
        release.wait(timeout=2)
        return {"choices": [{"finish_reason": "stop", "text": "{}"}]}

    begin = time.monotonic()
    try:
        with pytest.raises(TimeoutError, match="timed out"):
            extraction._call_llm(slow_model, "prompt", "test call")
        assert started.is_set()
        assert time.monotonic() - begin < 0.75
    finally:
        release.set()

    assert extraction._llm_inference_lock.acquire(timeout=1)
    extraction._llm_inference_lock.release()


def test_llm_call_waits_for_inference_lock_within_call_timeout(monkeypatch):
    monkeypatch.setattr(config.llm, "timeout_seconds", 1.0)
    monkeypatch.setattr(config.llm, "max_retries", 1)
    extraction._llm_inference_lock.acquire()
    release_lock = threading.Timer(0.05, extraction._llm_inference_lock.release)
    release_lock.start()

    try:
        result = extraction._call_llm(
            lambda prompt, **kwargs: {
                "choices": [{"finish_reason": "stop", "text": "{}"}]
            },
            "prompt",
            "test lock wait",
        )
    finally:
        release_lock.join(timeout=1)
        if extraction._llm_inference_lock.locked():
            extraction._llm_inference_lock.release()

    assert result == "{}"


def test_llm_call_times_out_while_waiting_for_inference_lock(monkeypatch):
    monkeypatch.setattr(config.llm, "timeout_seconds", 0.05)
    monkeypatch.setattr(config.llm, "max_retries", 1)
    extraction._llm_inference_lock.acquire()

    try:
        with pytest.raises(TimeoutError, match="waiting for the local model lock"):
            extraction._call_llm(lambda prompt, **kwargs: None, "prompt", "test lock timeout")
    finally:
        extraction._llm_inference_lock.release()


def test_pipeline_prioritizes_procurement_extraction(monkeypatch, tmp_path):
    from tender_extraction import main as main_module
    from tender_extraction.schemas import Chunk, ChunkMetadata

    pdf_path = tmp_path / "tender.pdf"
    pdf_path.write_bytes(b"%PDF-1.7")
    chunks = [
        Chunk(
            chunk_id="chunk_early",
            text="Page one tender evidence",
            metadata=ChunkMetadata(page=1),
        ),
        Chunk(
            chunk_id="chunk_late",
            text="Page four tender evidence",
            metadata=ChunkMetadata(page=4),
        ),
    ]
    calls = []
    retrieval_calls = []
    procurement_chunk_ids = []

    class StubRetriever:
        def __init__(self, persist_dir=None):
            pass

        def build_index(self, *args, **kwargs):
            pass

        def close(self):
            pass

    monkeypatch.setattr(
        main_module,
        "ingest_document",
        lambda path: [{"text": "EMD subject to clarification. Technical specifications and scope of work.", "is_ocr": False}],
    )
    monkeypatch.setattr(main_module, "extract_tables", lambda *args, **kwargs: [])
    monkeypatch.setattr(main_module, "release_multimodal_model", lambda: None)
    monkeypatch.setattr(main_module, "create_chunks", lambda *args, **kwargs: chunks)
    monkeypatch.setattr(main_module, "HybridRetriever", StubRetriever)
    monkeypatch.setattr(main_module, "discover_document_topic", lambda pages: "topic")
    monkeypatch.setattr(main_module, "build_targeted_queries", lambda topic: ["topic"] * 8)

    def retrieve(_self, queries, top_k, mode):
        retrieval_calls.append((queries, mode))
        if mode == "procurement":
            return [
                {"chunk": chunks[0], "score": 0.5},
                {"chunk": chunks[1], "score": 0.5},
            ]
        return [{"chunk": chunks[1], "score": 0.5}]

    monkeypatch.setattr(
        main_module.TenderExtractionPipeline,
        "_multi_query_retrieve",
        retrieve,
    )

    def extract_procurement(procurement_chunks, _topic):
        calls.append("procurement")
        procurement_chunk_ids.extend(
            hit["chunk"].chunk_id for hit in procurement_chunks
        )
        return {}

    monkeypatch.setattr(
        main_module,
        "extract_procurement_details",
        extract_procurement,
    )
    monkeypatch.setattr(
        main_module,
        "extract_specifications_and_scope",
        lambda *args: calls.append("combined") or ([], {"summary": "NOT_FOUND"}),
    )

    main_module.TenderExtractionPipeline(persist_dir=":memory:").run(str(pdf_path))

    assert calls == ["procurement", "combined"]
    assert [mode for _, mode in retrieval_calls] == ["spec", "scope", "procurement"]
    assert "धरोहर राशि" in retrieval_calls[-1][0][0]
    assert procurement_chunk_ids == ["chunk_early", "chunk_late"]


def test_cross_encoder_reranking_caps_candidate_pool_at_six(monkeypatch):
    from tender_extraction import retrieval as retrieval_module

    scored_pair_count = []

    class FakeCrossEncoder:
        def predict(self, pairs):
            scored_pair_count.append(len(pairs))
            return list(range(len(pairs)))

    monkeypatch.setattr(config.retrieval, "rerank_top_k", 50)
    monkeypatch.setattr(
        retrieval_module,
        "_get_cross_encoder",
        lambda: FakeCrossEncoder(),
    )
    candidates = [
        {
            "chunk": Chunk(
                chunk_id=f"rerank_{index}",
                text=f"Candidate {index}",
                metadata=ChunkMetadata(page=index + 1),
            ),
            "score": 1.0 - index / 100,
        }
        for index in range(100)
    ]
    retriever = HybridRetriever(persist_dir=":memory:")

    try:
        results = retriever._rerank_parent_candidates(
            "procurement requirements",
            candidates,
            top_k=80,
        )
    finally:
        retriever.close()

    assert scored_pair_count == [6]
    assert len(results) == 80


def test_multi_query_retrieval_skips_discarded_reranking(monkeypatch):
    from tender_extraction import main as main_module

    chunks = [
        Chunk(
            chunk_id=chunk_id,
            text=chunk_id,
            metadata=ChunkMetadata(page=1),
        )
        for chunk_id in ("first", "second")
    ]
    calls = []

    class StubRetriever:
        def retrieve(self, query, top_k, rerank):
            calls.append((query, top_k, rerank))
            return [
                {"chunk": chunks[0], "score": 0.5},
                {"chunk": chunks[1], "score": 0.8},
            ]

    pipeline = main_module.TenderExtractionPipeline(persist_dir=":memory:")
    pipeline._retriever = StubRetriever()

    results = pipeline._multi_query_retrieve(
        ["query one", "query two"], top_k=2, mode="generic"
    )

    assert calls == [
        ("query one", 2, False),
        ("query two", 2, False),
    ]
    assert [item["chunk"].chunk_id for item in results] == ["second", "first"]
