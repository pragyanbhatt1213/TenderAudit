"""
test_gem_scoring.py — Tests for the hard-gate eligibility engine,
bilingual normalization, and Qdrant collection isolation.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tender_extraction.scoring import evaluate_hard_gates, score_tender_match
from tender_extraction.normalization import normalize_bilingual_text
from tender_extraction.schemas import Chunk, ChunkMetadata


def _base_profile(**overrides):
    """Generic bidder profile for testing."""
    profile = {
        "company_name": "",
        "sector": "General",
        "currency": "INR",
        "avg_annual_turnover_3yr": 15_000_000,
        "years_of_experience": 8,
        "is_mse_registered": True,
        "is_startup_registered": False,
        "max_emd_capacity": 500_000,
        "operating_states": ["Delhi", "Uttar Pradesh", "Haryana"],
        "certifications": ["ISO 9001:2015", "GST Registered"],
        "capabilities": ["General Services", "Supply"],
        "exclusions": ["Restricted Work"],
    }
    profile.update(overrides)
    return profile


def _base_tender_result(**overrides):
    """Minimal tender extraction result for testing."""
    result = {
        "technical_specifications": [],
        "scope_of_work": {"summary": "General services", "deliverables": [], "exclusions": [], "locations": [], "references": []},
        "accuracy_score": 85.0,
        "metadata": None,
        "emd_and_exemptions": {
            "emd_required": True,
            "emd_amount": 200_000,
            "currency": "INR",
            "mse_exemption_allowed": True,
            "startup_exemption_allowed": False,
        },
        "eligibility_criteria": {
            "min_avg_annual_turnover": 10_000_000,
            "turnover_years": 3,
            "mse_turnover_relaxation": False,
            "min_experience_years": 5,
            "mse_experience_relaxation": False,
            "required_certifications": ["ISO 9001:2015"],
        },
        "delivery_locations": [
            {"location_name": "Central Office", "city": "New Delhi", "state": "Delhi", "quantity": 10},
        ],
        "boq_items": [],
        "compliance_red_flags": [],
    }
    result.update(overrides)
    return result


def test_mse_exemption_bypasses_emd():
    """
    When a bidder is MSE-registered and the tender allows MSE EMD exemption,
    the EMD gate should PASS even if emd_amount > max_emd_capacity.
    """
    profile = _base_profile(
        is_mse_registered=True,
        max_emd_capacity=100_000,  # well below EMD of 200,000
    )
    result = _base_tender_result(
        emd_and_exemptions={
            "emd_required": True,
            "emd_amount": 200_000,
            "mse_exemption_allowed": True,
            "startup_exemption_allowed": False,
        },
    )

    eval_result = evaluate_hard_gates(profile, result)

    emd_gate = next(g for g in eval_result["gate_results"] if g["gate"] == "EMD Capacity")
    assert emd_gate["status"] == "PASS", f"Expected EMD gate PASS with MSE exemption, got: {emd_gate}"
    assert "exemption" in emd_gate["reason"].lower()


def test_emd_currency_mismatch_requires_review():
    profile = _base_profile(currency="USD", is_mse_registered=False)
    result = _base_tender_result(
        emd_and_exemptions={
            "emd_required": True,
            "emd_amount": 200_000,
            "currency": "INR",
            "mse_exemption_allowed": False,
            "startup_exemption_allowed": False,
        },
    )

    eval_result = evaluate_hard_gates(profile, result)

    emd_gate = next(g for g in eval_result["gate_results"] if g["gate"] == "EMD Capacity")
    assert emd_gate["status"] == "CONDITIONAL"
    assert eval_result["eligibility_status"] == "CONDITIONAL"
    assert eval_result["hard_gates_passed"] is False


def test_disqualified_on_insufficient_turnover():
    """
    When required turnover exceeds bidder turnover and MSE turnover relaxation
    is NOT offered, the bidder must be DISQUALIFIED.
    """
    profile = _base_profile(
        avg_annual_turnover_3yr=5_000_000,  # below required 10M
        is_mse_registered=True,
    )
    result = _base_tender_result(
        eligibility_criteria={
            "min_avg_annual_turnover": 10_000_000,
            "mse_turnover_relaxation": False,  # no relaxation
            "min_experience_years": 3,
            "mse_experience_relaxation": False,
            "required_certifications": [],
        },
    )

    eval_result = evaluate_hard_gates(profile, result)

    turnover_gate = next(g for g in eval_result["gate_results"] if g["gate"] == "Turnover")
    assert turnover_gate["status"] == "FAIL"
    assert eval_result["eligibility_status"] == "DISQUALIFIED"
    assert eval_result["hard_gates_passed"] is False


def test_disqualified_match_score_is_capped(monkeypatch):
    profile = _base_profile(
        avg_annual_turnover_3yr=5_000_000,
        is_mse_registered=True,
    )
    result = _base_tender_result(
        eligibility_criteria={
            "min_avg_annual_turnover": 10_000_000,
            "mse_turnover_relaxation": False,
            "min_experience_years": 3,
            "mse_experience_relaxation": False,
            "required_certifications": [],
        },
    )
    monkeypatch.setattr(
        "tender_extraction.scoring._run_llm_scoring",
        lambda *_: {"match_score": 90, "cost_feasibility": "High", "reasoning": "test"},
    )

    score = score_tender_match(profile, result)

    assert score["eligibility_status"] == "DISQUALIFIED"
    assert score["match_score"] <= 25


def test_scoring_uses_hard_gate_fallback_when_llm_output_truncates(monkeypatch):
    def truncated_score(*_):
        raise ValueError("LLM output was truncated")

    monkeypatch.setattr(
        "tender_extraction.scoring._run_llm_scoring",
        truncated_score,
    )

    score = score_tender_match(_base_profile(), _base_tender_result())

    assert score["match_score"] == 100
    assert "hard-gate pass rate" in score["reasoning"]
    assert score["eligibility_status"] == "ELIGIBLE"


def test_bilingual_normalization_strips_devanagari():
    """
    normalize_bilingual_text() should strip Devanagari/slash prefixes
    and keep English text intact.
    """
    assert "Bid Number" in normalize_bilingual_text("बिड संख्या / Bid Number")
    result = normalize_bilingual_text("बयाना राशि / EMD Amount")
    assert "EMD Amount" in result
    assert "बयाना" not in result

    result2 = normalize_bilingual_text("Tender ID / निविदा आईडी")
    assert "Tender ID" in result2
    assert "निविदा" not in result2

    plain = "Technical Specifications for Diesel Generator Set"
    assert normalize_bilingual_text(plain) == plain

    assert normalize_bilingual_text("") == ""


def test_qa_retrieval_boosts_table_chunks():
    from tender_extraction.retrieval import HybridRetriever

    table_chunk = Chunk(
        chunk_id="table_chunk",
        text="Structured item detail",
        metadata=ChunkMetadata(page=1, section="Table", chunk_type="table"),
    )
    paragraph_chunk = Chunk(
        chunk_id="paragraph_chunk",
        text="Narrative item detail",
        metadata=ChunkMetadata(page=1, section="Body", chunk_type="paragraph"),
    )
    retriever = HybridRetriever(persist_dir=":memory:")
    retriever.retrieve = lambda query, top_k: [
        {"chunk": paragraph_chunk, "score": 1.0},
        {"chunk": table_chunk, "score": 1.0},
    ]
    try:
        results = retriever.retrieve_question_chunks("item details", top_k=2)
    finally:
        retriever.close()

    assert results[0]["chunk"].chunk_id == "table_chunk"
    assert results[0]["score"] == 1.25


def test_qdrant_collection_isolation():
    """
    Two jobs uploading identically named PDFs must get independent
    Qdrant collections via job_id-scoped names.
    """
    from tender_extraction.main import TenderExtractionPipeline
    from tender_extraction.retrieval import HybridRetriever

    persist_dir = tempfile.mkdtemp(prefix="tenderaudit-test-qdrant-isolation-")

    chunks_job_a = [
        Chunk(
            chunk_id="a_chunk_1",
            text="Job A: Item alpha conforms to specification A.",
            metadata=ChunkMetadata(page=1, section="Materials", chunk_type="paragraph"),
        ),
    ]
    chunks_job_b = [
        Chunk(
            chunk_id="b_chunk_1",
            text="Job B: Item beta conforms to specification B.",
            metadata=ChunkMetadata(page=1, section="Materials", chunk_type="paragraph"),
        ),
    ]

    retriever = None
    try:
        retriever = HybridRetriever(persist_dir=persist_dir)

        same_filename = Path("same-document.pdf")
        collection_a = TenderExtractionPipeline(job_id="job_aaa")._collection_name(same_filename)
        collection_b = TenderExtractionPipeline(job_id="job_bbb")._collection_name(same_filename)
        assert collection_a != collection_b
        retriever.build_index(chunks_job_a, collection_name=collection_a, force_rebuild=True)
        retriever.build_index(chunks_job_b, collection_name=collection_b, force_rebuild=True)

        retriever._collection_name = collection_a
        retriever._parents = {c.chunk_id: c for c in chunks_job_a}
        retriever._child_chunks = [{"text": c.text, "parent_id": c.chunk_id} for c in chunks_job_a]
        from rank_bm25 import BM25Okapi
        retriever._bm25 = BM25Okapi([c.text.lower().split() for c in chunks_job_a])

        results_a = retriever.retrieve("item alpha", top_k=3)
        assert len(results_a) > 0
        assert "alpha" in results_a[0]["chunk"].text.lower()

        retriever._collection_name = collection_b
        retriever._parents = {c.chunk_id: c for c in chunks_job_b}
        retriever._child_chunks = [{"text": c.text, "parent_id": c.chunk_id} for c in chunks_job_b]
        retriever._bm25 = BM25Okapi([c.text.lower().split() for c in chunks_job_b])

        results_b = retriever.retrieve("item beta", top_k=3)
        assert len(results_b) > 0
        assert "beta" in results_b[0]["chunk"].text.lower()
    finally:
        if retriever is not None:
            retriever.close()
        shutil.rmtree(persist_dir, ignore_errors=True)


def test_jurisdiction_gate_fails_on_missing_states():
    """
    If the tender requires delivery to a state not in the bidder's
    operating_states, the Jurisdiction gate should FAIL.
    """
    profile = _base_profile(operating_states=["Delhi", "Haryana"])
    result = _base_tender_result(
        delivery_locations=[
            {"location_name": "Office", "state": "Kerala", "quantity": 5},
        ],
    )

    eval_result = evaluate_hard_gates(profile, result)

    jurisdiction_gate = next(g for g in eval_result["gate_results"] if g["gate"] == "Jurisdiction")
    assert jurisdiction_gate["status"] == "FAIL"
    assert "kerala" in jurisdiction_gate["reason"].lower()


def test_eligible_profile_passes_all_gates():
    """A well-qualified profile should pass all hard gates."""
    profile = _base_profile(
        avg_annual_turnover_3yr=50_000_000,
        years_of_experience=15,
        max_emd_capacity=1_000_000,
    )
    result = _base_tender_result()

    eval_result = evaluate_hard_gates(profile, result)

    assert eval_result["eligibility_status"] == "ELIGIBLE"
    assert eval_result["hard_gates_passed"] is True
    assert all(g["status"] == "PASS" for g in eval_result["gate_results"])


def test_mse_turnover_relaxation():
    """
    When a tender offers MSE turnover relaxation and the bidder is MSE-registered,
    the Turnover gate should PASS even if bidder turnover < required.
    """
    profile = _base_profile(
        avg_annual_turnover_3yr=5_000_000,
        is_mse_registered=True,
    )
    result = _base_tender_result(
        eligibility_criteria={
            "min_avg_annual_turnover": 10_000_000,
            "mse_turnover_relaxation": True,  # relaxation offered
            "min_experience_years": 3,
            "mse_experience_relaxation": False,
            "required_certifications": [],
        },
    )

    eval_result = evaluate_hard_gates(profile, result)

    turnover_gate = next(g for g in eval_result["gate_results"] if g["gate"] == "Turnover")
    assert turnover_gate["status"] == "PASS"
    assert "relaxation" in turnover_gate["reason"].lower()
