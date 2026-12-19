import pytest
from fastapi.testclient import TestClient
from tests.test_phase4_2_multiformat import _setup_env, _make_pdf_bytes, _make_xlsx_bytes, _poll
from api.main import app
from tender_extraction import retrieval, main
from tender_extraction.schemas import Chunk, ChunkMetadata


def test_embedding_cache_miss_keeps_bm25(monkeypatch):
    calls = []
    def missing():
        calls.append(1)
        raise OSError("model.safetensors missing")
    monkeypatch.setattr(retrieval, "get_embedding_model", missing)
    engine = retrieval.HybridRetriever(persist_dir=":memory:")
    try:
        engine.build_index([Chunk(chunk_id=str(i), text=text, metadata=ChunkMetadata(page=i+1, section="Terms"))
                            for i, text in enumerate(["annual turnover", "delivery address", "warranty length"])])
        assert engine.retrieve("turnover", top_k=1)[0]["chunk"].chunk_id == "0"
        assert engine.lexical_only and len(calls) == 1
    finally:
        engine.close()


@pytest.mark.parametrize("failure,hint", [
    (RuntimeError("LLM model not found at: private/local/path"), "LLM_MODEL_PATH"),
    (TimeoutError("AI procurement generation timed out"), "LLM_TIMEOUT_SECONDS"),
])
def test_model_failure_preserves_pdf_and_spreadsheet(tmp_path, monkeypatch, failure, hint):
    _setup_env(tmp_path, monkeypatch)
    text = "EMD Amount 5000\nBid End Date/Time 21-12-2026 16:00:00"
    def unavailable(self, *args, **kwargs):
        self.ingested_pages = [{"page": 1, "text": text, "is_ocr": True}]
        raise failure
    monkeypatch.setattr(main.TenderExtractionPipeline, "run", unavailable)
    with TestClient(app) as client:
        pkg = client.post("/tenders", json={"title":"Full recovery"}).json()["id"]
        for name, data in [("main.pdf",_make_pdf_bytes(text.splitlines())), ("boq.xlsx",_make_xlsx_bytes())]:
            client.post(f"/tenders/{pkg}/documents", files={"file":(name,data)}).raise_for_status()
        rid = client.post(f"/tenders/{pkg}/runs", json={"mode":"full"}).json()["run_id"]
        assert _poll(client,pkg,rid)["status"] == "done"
        report = client.get(f"/tenders/{pkg}/runs/{rid}/export").json()
        assert report["coverage"]["analyzed_count"] == 2 and len(report["boq_items"]) == 2
        assert report["review_status"] == "review_required"
        assert any(e["field"]=="emd_amount" and e["value"]==5000 for e in report["evidence"])
        assert any(d["stage"]=="quick_fallback" for d in report["coverage"]["documents"])
        assert hint in str(report["review_notes"])
        assert "private/local/path" not in str(report)

