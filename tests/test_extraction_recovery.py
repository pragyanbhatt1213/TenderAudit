import json

from tender_extraction import extraction
from tender_extraction.config import config
from tender_extraction.schemas import ProcurementExtraction


def test_call_llm_recovers_truncated_procurement_json():
    payload = ProcurementExtraction().model_dump()
    truncated = json.dumps(payload, ensure_ascii=False)[:-1]

    def fake_llm(_prompt, **_kwargs):
        return {
            "choices": [{"finish_reason": "length", "text": truncated}],
        }

    repaired = extraction._call_llm(
        fake_llm,
        "prompt",
        msg="recovery test",
        max_tokens=1200,
    )

    assert ProcurementExtraction.model_validate(json.loads(repaired)) == (
        ProcurementExtraction()
    )


def test_truncated_json_recovery_discards_incomplete_trailing_value():
    truncated = (
        '{"metadata": null, "boq_items": [{"item_name": "Item"}], '
        '"delivery_locations": [{"city": "New'
    )

    recovered = extraction._repair_truncated_json(truncated)
    parsed = json.loads(recovered)

    assert parsed == {
        "metadata": None,
        "boq_items": [{"item_name": "Item"}],
    }


def test_procurement_extraction_reserves_context_for_2048_completion_tokens(
    monkeypatch,
):
    observed = {}
    payload = ProcurementExtraction().model_dump()

    monkeypatch.setattr(extraction, "load_model", lambda: object())
    monkeypatch.setattr(extraction, "_get_json_grammar", lambda _schema: None)

    def fake_build_prompt(_chunks, _builder, max_input_tokens):
        observed["prompt_tokens"] = max_input_tokens
        return "bounded prompt"

    def fake_call_llm(_llm, _prompt, _message, **kwargs):
        observed["completion_tokens"] = kwargs["max_tokens"]
        return json.dumps(payload)

    monkeypatch.setattr(extraction, "_build_bounded_prompt", fake_build_prompt)
    monkeypatch.setattr(extraction, "_call_llm", fake_call_llm)
    monkeypatch.setattr(config.llm, "n_ctx", 4096)

    extraction.extract_procurement_details([{"chunk": {}}])

    assert observed == {"prompt_tokens": 1800, "completion_tokens": 2048}
    assert observed["prompt_tokens"] + observed["completion_tokens"] + 128 <= 4096


def test_procurement_extraction_defaults_missing_compliance_red_flags(monkeypatch):
    payload = ProcurementExtraction().model_dump()
    payload.pop("compliance_red_flags")

    monkeypatch.setattr(extraction, "load_model", lambda: object())
    monkeypatch.setattr(extraction, "_get_json_grammar", lambda _schema: None)
    monkeypatch.setattr(
        extraction,
        "_build_bounded_prompt",
        lambda _chunks, _builder, _max_tokens: "prompt",
    )
    monkeypatch.setattr(
        extraction,
        "_call_llm",
        lambda *_args, **_kwargs: json.dumps(payload),
    )

    result = extraction.extract_procurement_details([{"chunk": {}}])

    assert result["compliance_red_flags"] == []
