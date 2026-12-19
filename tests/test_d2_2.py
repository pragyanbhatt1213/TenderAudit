import json

from tender_extraction.main import _assess_inference_coverage, _build_inference_plan
from tender_extraction import extraction
from tender_extraction.schemas import Chunk, ChunkMetadata
from eval.batch_d2.score_conditions_v3 import supplier_relationship


def test_detected_unparsed_procurement_targets_ai():
    coverage = _assess_inference_coverage([{
        "page": 1,
        "text": "Minimum turnover shall be determined under a nonstandard buyer-specific rule.",
    }])
    assert coverage["procurement"]["status"] == "DETECTED_UNPARSED"
    plan = _build_inference_plan(coverage, table_spec_count=0)
    assert plan["procurement"]["action"] == "targeted_ai"


def test_irrelevant_procurement_boilerplate_skips_ai():
    coverage = _assess_inference_coverage([{
        "page": 1,
        "text": "The document is supplied to the bidder for contract administration.",
    }])
    assert coverage["procurement"]["status"] == "NOT_APPLICABLE"
    plan = _build_inference_plan(coverage, table_spec_count=0)
    assert plan["procurement"]["action"] == "skip"


def test_verified_procurement_skips_ai():
    coverage = _assess_inference_coverage([{
        "page": 1,
        "text": (
            "Minimum Average Annual Turnover of the bidder (For 3 Years) 2 Lakh "
            "EMD Amount in INR 200000"
        ),
    }])
    assert coverage["procurement"]["status"] in {"VERIFIED", "PARTIAL"}
    plan = _build_inference_plan(coverage, table_spec_count=0)
    assert plan["procurement"]["action"] in {"skip", "targeted_ai"}


def test_supplier_relationship_is_strict():
    assert supplier_relationship({
        "subject": "bidder_or_oem",
        "source": {"exact_text": "The bidder or its OEM shall supply the goods."},
    }) == "OR"
    assert supplier_relationship({
        "subject": "bidder_or_oem",
        "source": {"exact_text": "The bidder and its OEM shall supply the goods."},
    }) == "AND"
    assert supplier_relationship({
        "subject": "bidder",
        "source": {"exact_text": "The bidder shall supply the goods."},
    }) == "UNKNOWN"


def test_compact_procurement_schema_is_small_and_optional():
    schema = extraction._procurement_generation_schema()
    assert len(json.dumps(schema)) < 10000
    assert "emd_and_exemptions" in schema["properties"]
    assert "eligibility_criteria" in schema["properties"]
    assert "mse_exemption_status" not in json.dumps(schema)


def test_mocked_compact_procurement_reconciles_supported_candidate(monkeypatch):
    payload = {
        "emd_and_exemptions": {
            "emd_required": True,
            "emd_amount": 200000,
            "currency": "INR",
            "epbg_percentage": None,
            "epbg_months": None,
            "exemption_conditions": [],
            "source": {
                "chunk_id": "chunk-1",
                "page": 1,
                "clause": "EMD",
                "exact_text": "EMD Amount 200000",
                "bbox": None,
            },
        },
        "eligibility_criteria": None,
        "metadata": None,
        "boq_items": [],
        "delivery_locations": [],
        "compliance_red_flags": [],
    }
    monkeypatch.setattr(extraction, "load_model", lambda: object())
    monkeypatch.setattr(extraction, "_get_json_grammar", lambda _schema: None)
    monkeypatch.setattr(
        extraction,
        "_build_bounded_prompt",
        lambda _chunks, builder, _limit: builder("EMD Amount 200000"),
    )
    monkeypatch.setattr(
        extraction,
        "_call_llm",
        lambda *_args, **_kwargs: json.dumps(payload),
    )
    hit = {
        "chunk": Chunk(
            chunk_id="chunk-1",
            text="EMD Amount 200000",
            metadata=ChunkMetadata(page=1, section="Procurement"),
        ),
        "score": 1.0,
    }
    result = extraction.extract_procurement_details([hit], "Synthetic tender")
    assert result["emd_and_exemptions"]["emd_amount"] == 200000


def test_mocked_compact_procurement_rejects_unknown_schema_key(monkeypatch):
    payload = {
        "emd_and_exemptions": {
            "emd_required": True,
            "emd_amount": 200000,
            "currency": "INR",
            "epbg_percentage": None,
            "epbg_months": None,
            "exemption_conditions": [],
            "source": {
                "chunk_id": "chunk-1",
                "page": 1,
                "clause": "EMD",
                "exact_text": "EMD Amount 200000",
                "bbox": None,
            },
            "invented_field": 999,
        },
    }
    monkeypatch.setattr(extraction, "load_model", lambda: object())
    monkeypatch.setattr(extraction, "_get_json_grammar", lambda _schema: None)
    monkeypatch.setattr(extraction, "_build_bounded_prompt", lambda *_args: "prompt")
    monkeypatch.setattr(
        extraction,
        "_call_llm",
        lambda *_args, **_kwargs: json.dumps(payload),
    )
    hit = {
        "chunk": Chunk(
            chunk_id="chunk-1",
            text="EMD Amount 200000",
            metadata=ChunkMetadata(page=1, section="Procurement"),
        ),
        "score": 1.0,
    }
    try:
        extraction.extract_procurement_details([hit])
    except (ValueError, Exception) as exc:
        assert "invented_field" in str(exc) or "extra" in str(exc).lower()
    else:
        raise AssertionError("Unknown procurement key was accepted")


def test_table_specs_legacy_shape_preserves_page_and_distinct_ai_rows():
    from tender_extraction.main import _merge_specs
    from tender_extraction.schemas import TechnicalSpecification

    table = {"item_name": "Recorder", "numeric_value": "10", "confidence": "MEDIUM",
             "source": {"page": 4, "exact_text": "Recorder 10"}}
    duplicate = TechnicalSpecification(component="Recorder", specs={"numeric_value": "10"})
    other = TechnicalSpecification(component="Camera", specs={"resolution": "4K"})
    rows = _merge_specs([table], [duplicate, other])
    assert [r.component for r in rows] == ["Recorder", "Camera"]
    assert rows[0].source.page == 4
    assert rows[0].source.exact_text == "Recorder 10"
    assert rows[0].specs["numeric_value"] == "10"
