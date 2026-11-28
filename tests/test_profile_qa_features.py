from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

import api.main as api_main
import pytest
from tender_extraction import qa
from tender_extraction.schemas import Chunk, ChunkMetadata


def test_profile_requires_name_and_explicit_capacity_fields():
    assert not api_main._profile_is_configured({
        "company_name": "",
        "avg_annual_turnover_3yr": 0,
        "years_of_experience": 0,
    })
    assert not api_main._profile_is_configured({"company_name": "Bidder"})
    assert api_main._profile_is_configured({
        "company_name": "Bidder",
        "annual_turnover": 0,
        "experience_years": 0,
    })


def test_profile_endpoint_reports_configuration_only_after_saving_fields(
    monkeypatch,
    tmp_path,
):
    profile_path = tmp_path / "company_profile.json"
    monkeypatch.setattr(api_main, "PROFILE_PATH", profile_path)

    profile = api_main.get_profile()
    assert profile["is_configured"] is False

    response = api_main.update_profile({
        "company_name": "Bidder",
        "annual_turnover": 0,
        "experience_years": 0,
    })

    assert response["is_configured"] is True
    assert response["profile"]["avg_annual_turnover_3yr"] == 0
    assert api_main.get_profile()["is_configured"] is True


def test_score_endpoint_does_not_evaluate_an_unconfigured_profile(monkeypatch, tmp_path):
    profile_path = tmp_path / "company_profile.json"
    profile_path.write_text(json.dumps({
        "company_name": "",
        "avg_annual_turnover_3yr": 0,
        "years_of_experience": 0,
    }), encoding="utf-8")
    monkeypatch.setattr(api_main, "PROFILE_PATH", profile_path)
    job_id = "unconfigured-score-test"
    with api_main._jobs_lock:
        api_main.jobs[job_id] = {"status": "done"}
    try:
        assert api_main.get_job_score(job_id) == {
            "error": "company profile not configured",
            "is_configured": False,
        }
        with pytest.raises(api_main.HTTPException) as error:
            api_main.evaluate_job_score(job_id)
        assert error.value.status_code == 409
    finally:
        with api_main._jobs_lock:
            api_main.jobs.pop(job_id, None)


def test_score_is_cached_and_serialized_per_job(monkeypatch, tmp_path):
    job_id = "score-cache-test"
    monkeypatch.setattr(api_main, "OUTPUT_DIR", tmp_path)
    profile = {
        "company_name": "Bidder",
        "avg_annual_turnover_3yr": 100,
        "years_of_experience": 5,
        "is_configured": True,
    }
    result = {"scope_of_work": {"summary": "Public procurement"}}
    calls = []

    def fake_score(company_profile, tender_result):
        calls.append((company_profile, tender_result))
        time.sleep(0.05)
        return {"match_score": 72, "reasoning": "A test score."}

    from tender_extraction import scoring

    monkeypatch.setattr(scoring, "score_tender_match", fake_score)
    with api_main._jobs_lock:
        api_main.jobs[job_id] = {"status": "done"}
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(
                lambda _: api_main._score_job(job_id, profile, result),
                range(2),
            ))
        assert len(calls) == 1
        assert results[0] == results[1]
        cache = json.loads((tmp_path / f"{job_id}_score.json").read_text(encoding="utf-8"))
        assert cache["score"]["profile_hash"] == api_main._profile_hash(profile)
        assert cache["score"]["match_score"] == 72

        updated_profile = {**profile, "avg_annual_turnover_3yr": 200}
        api_main._score_job(job_id, updated_profile, result)
        assert len(calls) == 2
    finally:
        with api_main._jobs_lock:
            api_main.jobs.pop(job_id, None)


def test_qa_digest_includes_structured_requirements_and_citations():
    digest = qa._build_structured_digest({
        "metadata": {
            "tender_id": "RFP-42",
            "submission_deadline": "2026-12-01",
            "source": {"page": 2, "chunk_id": "meta-2", "exact_text": "Submit by 1 December"},
        },
        "emd_and_exemptions": {
            "emd_amount": 25000,
            "currency": "INR",
            "source": {"page": 5, "chunk_id": "emd-5", "exact_text": "EMD: INR 25,000"},
        },
        "eligibility_criteria": {"min_experience_years": 3},
        "scope_of_work": {"summary": "Supply and installation"},
        "boq_items": [{"item_name": "Item A", "quantity": 4, "unit": "each"}],
    })

    assert "RFP-42" in digest
    assert "emd-5" in digest
    assert "min_experience_years" in digest
    assert "Item A" in digest


def test_qa_uses_ten_chunk_retrieval_and_adds_relevant_boost_queries(monkeypatch):
    session = qa.DocumentChatSession.__new__(qa.DocumentChatSession)
    session._ready = True
    session.topic = "Equipment supply"
    chunk = Chunk(
        chunk_id="emd-chunk",
        text="EMD and BOQ item quantities are stated here.",
        metadata=ChunkMetadata(page=4, section="Eligibility", chunk_type="table_row"),
    )

    class Retriever:
        def __init__(self):
            self.calls = []

        def retrieve_question_chunks(self, query, top_k):
            self.calls.append((query, top_k))
            return [{"chunk": chunk, "score": 1.0}]

    retriever = Retriever()
    session._retriever = retriever
    captured = {}

    def fake_answer(chunks, question, topic, structured_digest):
        captured.update(
            chunks=chunks,
            question=question,
            topic=topic,
            digest=structured_digest,
        )
        return {"answer": "Grounded", "citations": [], "confidence": "HIGH"}

    monkeypatch.setattr(qa, "answer_question", fake_answer)
    response = session.ask(
        "What are the EMD amount and BOQ quantities?",
        {"emd_and_exemptions": {"emd_amount": 1000}},
    )

    assert response["answer"] == "Grounded"
    assert retriever.calls
    assert all(top_k == 10 for _, top_k in retriever.calls)
    assert any("earnest money" in query.lower() for query, _ in retriever.calls)
    assert any("bill of quantities" in query.lower() for query, _ in retriever.calls)
    assert captured["digest"]
