from tender_extraction.eligibility import extract_structured_requirements
from api.tenders import _synchronize_exemption_summaries


def parse(*pages):
    return extract_structured_requirements(
        [{"page": index, "text": text} for index, text in enumerate(pages, 1)],
        document_id="batch-d",
    )


def test_past_performance_retains_complete_source_and_rule():
    text = (
        "5. Past Performance: The Bidder or its OEM should have supplied same or "
        "similar Category Products for 60% of bid quantity, in at least one of the "
        "last three Financial years before the bid opening date to any Central / "
        "State Govt Organization / PSU. Copies of relevant contracts (proving "
        "supply of cumulative order quantity in any one financial year) to be "
        "submitted along with bid."
    )

    [row] = parse(text)["eligibility_requirements"]

    assert row["category"] == "past_performance"
    assert row["subject"] == "bidder_or_oem"
    assert row["percentage_of_bid_quantity"] == "60"
    assert row["minimum_qualifying_years"] == 1
    assert row["lookback_years"] == 3
    assert row["product_scope"] == "same_or_similar"
    assert row["supply_basis"] == "cumulative_order_quantity_in_any_one_financial_year"
    assert row["source"]["page"] == 1
    assert row["source"]["exact_text"] == text
    assert row["verification_status"] == "source_verified"


def test_past_performance_uses_page_spans_and_stops_before_next_section():
    pages = [
        {
            "page": 2,
            "text": (
                "5. Past Performance: The Bidder or its OEM should have supplied "
                "same or similar Category Products for 60% of bid quantity in one "
                "of the last three Financial years to any Central / State Govt "
                "Organization / PSU."
            ),
        },
        {
            "page": 3,
            "text": (
                "Copies of relevant contracts (proving supply of cumulative order "
                "quantity in any one financial year) to be submitted along with bid.\n"
                "Delivery Schedule\nDelivery must occur within 30 days."
            ),
        },
    ]

    terms = extract_structured_requirements(pages, document_id="batch-d")
    [row] = terms["eligibility_requirements"]

    assert row["source"]["page"] == 2
    assert [source["page"] for source in row["sources"]] == [2, 3]
    assert all(
        source["exact_text"] in pages[source["page"] - 2]["text"]
        for source in row["sources"]
    )
    assert "Delivery Schedule" not in row["condition_text"]
    assert row["verification_status"] == "source_verified"


def test_clause_offsets_point_to_verbatim_page_text():
    from tender_extraction.eligibility.clauses import segment_page_clauses

    text = "Header\n  1. First line\n    continued text  "
    clause = segment_page_clauses(
        text, document_id="batch-d", page=4
    )[1]

    assert text[clause["source_start"]:clause["source_end"]] == clause["text"]
    assert clause["text"] == "1. First line\n    continued text"


def test_unverifiable_structured_citation_requires_review():
    from tender_extraction.eligibility import _verify_source_citations

    rows = [{
        "category": "past_performance",
        "source": {"page": 1, "exact_text": "Unsupported clause text"},
    }]

    notes = _verify_source_citations(rows, {1: "Different source page."})

    assert rows[0]["verification_status"] == "review_required"
    assert notes


def test_coverage_planner_enables_only_sections_with_source_signals():
    from tender_extraction.main import _assess_inference_coverage

    coverage = _assess_inference_coverage([{
        "text": "EMD amount is ₹10,000. Technical specifications: 5 kW pump."
    }])

    assert coverage["procurement"]["covered"]
    assert coverage["specifications"]["covered"]
    assert not coverage["scope"]["covered"]


def test_coverage_planner_recognizes_hindi_sections():
    from tender_extraction.main import _assess_inference_coverage

    coverage = _assess_inference_coverage([{
        "text": "ईएमडी जमा करें। तकनीकी विनिर्देश: 5 किलोवाट। कार्य का दायरा और आपूर्ति।"
    }])

    assert coverage["procurement"]["covered"]
    assert coverage["specifications"]["covered"]
    assert coverage["scope"]["covered"]


def test_procurement_prompt_schema_omits_derived_status_fields():
    from tender_extraction import extraction

    schema = extraction._procurement_generation_schema()
    emd = schema["properties"]["emd_and_exemptions"]["properties"]
    eligibility = schema["properties"]["eligibility_criteria"]["properties"]

    assert "mse_exemption_status" not in emd
    assert "startup_exemption_status" not in emd
    assert "mse_turnover_relaxation_status" not in eligibility
    assert "mse_experience_relaxation_status" not in eligibility


def test_combined_extraction_uses_one_generation(monkeypatch):
    import json
    from tender_extraction import extraction
    from tender_extraction.schemas import Chunk, ChunkMetadata

    monkeypatch.setattr(extraction, "load_model", lambda: object())
    monkeypatch.setattr(extraction, "_get_json_grammar", lambda schema: schema)
    monkeypatch.setattr(
        extraction,
        "_build_bounded_prompt",
        lambda hits, builder, token_limit: builder("Pump power 5 kW."),
    )
    monkeypatch.setattr(extraction, "_count_tokens", lambda text: len(text.split()))
    calls = []

    def generate(*args, **kwargs):
        calls.append(1)
        return json.dumps({
            "technical_specifications": [{
                "component": "Pump",
                "specs": {"power": "5 kW"},
                "source": {
                    "chunk_id": "chunk-1",
                    "page": 1,
                    "clause": "2",
                    "exact_text": "Pump power 5 kW.",
                    "bbox": None,
                },
                "confidence": 0.9,
            }],
            "scope_of_work": {
                "summary": "Supply and install a pump.",
                "deliverables": ["Pump"],
                "exclusions": [],
                "locations": [],
                "references": ["Clause 2"],
            },
        })

    monkeypatch.setattr(extraction, "_call_llm", generate)
    chunks = [{
        "chunk": Chunk(
            chunk_id="chunk-1",
            text="Pump power 5 kW.",
            metadata=ChunkMetadata(page=1),
        ),
        "score": 1.0,
    }]

    specs, scope = extraction.extract_specifications_and_scope(chunks)

    assert len(calls) == 1
    assert specs[0]["component"] == "Pump"
    assert scope["summary"] == "Supply and install a pump."


def test_llm_telemetry_uses_native_tokenizer_without_storing_text(monkeypatch):
    from tender_extraction import extraction

    class Tokenizer:
        def tokenize(self, text, *, add_bos, special):
            return list(text)

    monkeypatch.setattr(extraction, "_call_llm_impl", lambda *args: '{"ok": true}')
    prompt_text = "UNIQUE_SENSITIVE_PROMPT_VALUE"

    with extraction.collect_llm_telemetry("local_gpu") as telemetry:
        assert extraction._call_llm(Tokenizer(), prompt_text, "test call") == '{"ok": true}'

    [call] = telemetry["calls"]
    assert call["status"] == "completed"
    assert call["prompt_tokens"] == len(prompt_text.encode())
    assert call["completion_tokens"] == len(b'{"ok": true}')
    assert prompt_text not in repr(telemetry)


def test_full_ai_rejects_unidentified_selected_source():
    from tender_extraction.schemas import Chunk, ChunkMetadata
    from tender_extraction.validation import validate_extractions

    chunks = [{
        "chunk": Chunk(
            chunk_id="selected-1",
            text="Pump power 5 kW.",
            metadata=ChunkMetadata(page=2),
        ),
        "score": 1.0,
    }]
    result = validate_extractions(
        {
            "technical_specifications": [{
                "component": "Pump",
                "specs": {"power": "5 kW"},
                "source": {
                    "chunk_id": "NOT_FOUND",
                    "page": 2,
                    "exact_text": "Pump power 5 kW.",
                },
            }],
            "scope_of_work": {},
        },
        chunks,
        require_selected_chunk_id=True,
    )

    assert result["technical_specifications"] == []
    assert result["review_notes"]


def test_partial_relaxation_combines_experience_and_turnover_thresholds():
    text = (
        "MSE Relaxation for Years Of Experience and Turnover\n"
        "Yes | Partial | Experience - 1 year (s) | Turn over value - 1 (in lakhs)\n"
        "Startup Relaxation for Years Of Experience and Turnover\n"
        "Yes | Partial | Experience - 1 year (s) | Turn over value - 1 (in lakhs)"
    )

    rows = parse(text)["exemptions"]

    assert len(rows) == 2
    for row in rows:
        assert row["requirements"] == ["experience", "turnover"]
        assert row["status"] == "conditional"
        assert row["relaxation"] == "partial"
        assert row["reduced_experience_years"] == "1"
        assert row["reduced_turnover_inr"] == "100000"
        assert row["source"]["exact_text"] in text


def test_experience_only_partial_relaxation_is_not_lost():
    text = "MSE Relaxation for Years Of Experience\nYes | Partial | Experience - 1 year (s)"

    [row] = parse(text)["exemptions"]

    assert row["requirements"] == ["experience"]
    assert row["reduced_experience_years"] == "1"
    assert row["verification_status"] == "source_verified"


def test_conditional_emd_exemption_keeps_proof_and_trader_exclusion_together():
    text = (
        "EMD EXEMPTION: The bidder seeking EMD exemption, must submit the valid "
        "supporting document for the relevant category as per GeM GTC with the bid. "
        "Under MSE category, only manufacturers for goods and Service Providers "
        "for Services are eligible for exemption from EMD. Traders are excluded "
        "from the purview of this Policy."
    )

    [row] = [
        row for row in parse(text)["exemptions"]
        if row["beneficiary"] == "mse" and "emd" in row["requirements"]
    ]

    assert row["status"] == "conditional"
    assert row["required_proof"]
    assert row["exclusions"] == ["traders"]
    assert "manufacturer" in row["source"]["exact_text"].lower()
    assert "service provider" in row["source"]["exact_text"].lower()
    assert row["source"]["exact_text"] in text


def test_ai_exemption_summaries_are_replaced_by_explicit_source_flags():
    report = {
        "eligibility_criteria": {
            "mse_experience_relaxation": True,
            "mse_turnover_relaxation": True,
        },
        "emd_and_exemptions": {
            "mse_exemption_allowed": True,
            "startup_exemption_allowed": True,
        },
        "exemptions": [
            {
                "beneficiary": "mse",
                "requirements": ["experience", "turnover"],
                "status": "not_allowed",
                "kind": "table",
            },
            {
                "beneficiary": "mse",
                "requirements": ["emd"],
                "status": "conditional",
                "kind": "clause",
                "required_proof": "valid category document",
                "conditions": ["Submit the document with the bid."],
            },
            {
                "beneficiary": "startup",
                "requirements": ["emd"],
                "status": "ambiguous",
                "kind": "clause",
            },
        ],
    }

    _synchronize_exemption_summaries(report)

    assert report["eligibility_criteria"]["mse_experience_relaxation"] is False
    assert report["eligibility_criteria"]["mse_turnover_relaxation"] is False
    assert report["emd_and_exemptions"]["mse_exemption_allowed"] is True
    assert report["emd_and_exemptions"]["startup_exemption_allowed"] is None
    assert report["emd_and_exemptions"]["mse_exemption_status"] == "conditional"
    assert report["emd_and_exemptions"]["startup_exemption_status"] == "ambiguous"
    assert report["eligibility_criteria"]["mse_experience_relaxation_status"] == "not_allowed"


def test_partial_or_ambiguous_evidence_does_not_grant_summary_exemptions():
    report = {
        "eligibility_criteria": {"mse_turnover_relaxation": True},
        "emd_and_exemptions": {"mse_exemption_allowed": True},
        "exemptions": [
            {
                "beneficiary": "mse",
                "requirements": ["turnover"],
                "status": "allowed",
                "kind": "table",
            },
            {
                "beneficiary": "mse",
                "requirements": ["emd"],
                "status": "conditional",
                "kind": "clause",
                "conditions": ["Submit a document."],
            },
        ],
    }

    _synchronize_exemption_summaries(report)

    assert report["eligibility_criteria"]["mse_turnover_relaxation"] is True
    assert report["emd_and_exemptions"]["mse_exemption_allowed"] is None
    assert report["emd_and_exemptions"]["mse_exemption_status"] == "ambiguous"


def test_permission_summary_distinguishes_unknown_and_conflicting_evidence():
    report = {
        "eligibility_criteria": {"mse_turnover_relaxation": True},
        "emd_and_exemptions": {"startup_exemption_allowed": True},
        "exemptions": [
            {
                "beneficiary": "mse",
                "requirements": ["turnover"],
                "status": "allowed",
                "kind": "table",
            },
            {
                "beneficiary": "mse",
                "requirements": ["turnover"],
                "status": "not_allowed",
                "kind": "table",
            },
        ],
    }

    _synchronize_exemption_summaries(report)

    assert report["eligibility_criteria"]["mse_turnover_relaxation"] is None
    assert report["eligibility_criteria"]["mse_turnover_relaxation_status"] == "conflict"
    assert report["emd_and_exemptions"]["startup_exemption_allowed"] is None
    assert report["emd_and_exemptions"]["startup_exemption_status"] == "not_stated"
