from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from tender_extraction import extraction, ocr_backends
from tender_extraction.main import _validate_ingested_pages
from tender_extraction.normalization import normalize_bilingual_text
from tender_extraction.ocr_backends import OCRPageResult, PaddleStructureBackend, TesseractBackend
from tender_extraction.retrieval import HybridRetriever
from tender_extraction.schemas import Chunk, ChunkMetadata
from PIL import Image


def test_scope_prompt_avoids_fixture_leak_and_handles_hindi():
    prompt = extraction.build_scope_prompt(
        "Tender evidence without a stated scope.", topic="General procurement"
    )

    assert "Building A" not in prompt
    assert "excluding civil work" not in prompt
    assert "Hindi (Devanagari)" in prompt
    assert "रू0 1,66,000 is 166000" in prompt
    assert "10530000 INR" in prompt


def test_scanned_pdf_without_extracted_text_has_actionable_error():
    pages = [{
        "page": 1,
        "text": "",
        "is_ocr": True,
        "page_mode": "SCANNED_OR_PHOTO",
    }]

    try:
        _validate_ingested_pages(pages, "scan.pdf")
    except RuntimeError as exc:
        assert str(exc) == (
            "OCR could not read scanned pages—ensure Tesseract Hindi/English data "
            "(hin+eng) or PaddleOCR is installed"
        )
    else:
        raise AssertionError("Expected an actionable error for unreadable scanned pages.")


def test_tesseract_language_data_is_prepared_in_local_directory(monkeypatch, tmp_path):
    local_data = tmp_path / "tessdata"
    monkeypatch.setattr(ocr_backends, "_LOCAL_TESSDATA", local_data)
    monkeypatch.setattr(ocr_backends, "_tessdata_directories", lambda _: [])
    monkeypatch.delenv("TESSDATA_PREFIX", raising=False)

    def fake_download(language, destination):
        destination.write_bytes(b"traineddata" * 100)

    monkeypatch.setattr(ocr_backends, "_download_traineddata", fake_download)
    ocr_backends._ensure_tesseract_language_data("tesseract")

    assert (local_data / "eng.traineddata").is_file()
    assert (local_data / "hin.traineddata").is_file()
    assert ocr_backends.os.environ["TESSDATA_PREFIX"] == str(local_data)


def test_multilingual_retrieval_encodes_normalized_unprefixed_query(monkeypatch):
    import tender_extraction.retrieval as retrieval

    query = "बिड संख्या / Bid Number"
    encoded_inputs = []

    class FakeEmbeddingModel:
        def encode(self, texts, **kwargs):
            encoded_inputs.extend(texts)
            return np.array([[1.0, 0.0]])

    class FakeBM25:
        def get_scores(self, tokens):
            return [1.0]

    class FakeQdrant:
        def query_points(self, **kwargs):
            return SimpleNamespace(points=[])

    chunk = Chunk(
        chunk_id="bilingual",
        text="Bid Number: RFP-1",
        metadata=ChunkMetadata(page=1),
    )
    retriever = HybridRetriever(persist_dir=":memory:")
    qdrant = retriever._qdrant
    try:
        retriever._qdrant = FakeQdrant()
        retriever._collection_name = "test"
        retriever._bm25 = FakeBM25()
        retriever._child_chunks = [{"text": chunk.text, "parent_id": chunk.chunk_id}]
        retriever._parents = {chunk.chunk_id: chunk}
        retriever._rerank_parent_candidates = lambda _, candidates, __: candidates
        monkeypatch.setattr(
            retrieval,
            "get_embedding_model",
            lambda: FakeEmbeddingModel(),
        )

        assert retriever.retrieve(query, top_k=1)
        assert encoded_inputs == [normalize_bilingual_text(query)]
    finally:
        retriever._qdrant = qdrant
        retriever.close()


def test_paddle_empty_result_retries_tesseract(monkeypatch):
    backend = PaddleStructureBackend()
    backend._init_engine = lambda: None
    backend._is_structure = True
    backend._engine = lambda _: []
    monkeypatch.setattr(
        TesseractBackend,
        "extract_page",
        lambda self, image, page_num=1: OCRPageResult(
            text="हिंदी निविदा सामग्री",
        ),
    )

    result = backend.extract_page(Image.new("RGB", (200, 100), "white"), page_num=1)

    assert result.text == "हिंदी निविदा सामग्री"
