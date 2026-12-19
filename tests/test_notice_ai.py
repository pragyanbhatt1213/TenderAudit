import json

import pytest

from tender_extraction import notice_ai as notice
from tender_extraction.schemas import Chunk, ChunkMetadata


def test_routing_requires_local_qwen_and_independent_notice_terms(monkeypatch):
    monkeypatch.setattr(notice.llm.config.llm, "model_path", "models/Qwen2.5.gguf")
    monkeypatch.setattr(notice.llm, "resolve_llm_backend", lambda **kw: "local_gpu")
    page = {"text": "निविदा Corrigendum-4 विगत 5 वर्षों में अनुभव", "is_ocr": True}
    assert notice.supports_notice([page])
    assert not notice.supports_notice([{**page, "is_ocr": False}])
    assert not notice.supports_notice([{"text": "निविदा Corrigendum-4", "is_ocr": True}])
    monkeypatch.setattr(notice.llm, "resolve_llm_backend", lambda **kw: "gemini")
    assert not notice.supports_notice([page])


def test_one_pass_preserves_quotes_without_inventing_amounts(monkeypatch):
    text = "विगत 5 वर्षों में अनुभव और समान कार्य अनिवार्य है।\nनिविदा शुल्क में छूट प्राप्त है।"
    hit = {"chunk": Chunk(chunk_id="a1", text=text, metadata=ChunkMetadata(page=3))}
    monkeypatch.setattr(notice.llm, "load_model", object)
    monkeypatch.setattr(notice.llm, "_get_json_grammar", lambda schema: schema)
    monkeypatch.setattr(notice.llm, "_count_tokens", len)
    calls = []

    def generate(model, prompt, msg, grammar, max_tokens):
        calls.append(max_tokens)
        props = grammar["properties"]
        assert props["emd_exemption"]["enum"] == ["0"]
        return json.dumps({key: value["enum"][-1] for key, value in props.items()})

    monkeypatch.setattr(notice.llm, "_call_llm", generate)
    data, _, _, sources = notice.extract_notice([hit])
    assert calls == [128]
    assert data["emd_and_exemptions"] is None
    assert data["eligibility_criteria"] is None
    assert sources["similar_work"]["exact_text"] in text
    assert sources["similar_work"]["page"] == 3


@pytest.mark.parametrize("bad", [{}, {"scope": "7"}, {"scope": "0"}, {"scope": 1},
                                  {"scope": "1", "amount": 123}])
def test_rejects_unsupported_or_empty_output(bad):
    with pytest.raises(ValueError):
        notice._materialize(bad, {"1": {}}, {"scope": ["0", "1"]})


def test_ocr_lost_decimal_is_flagged_without_discarding_agreeing_page():
    from tender_extraction.eligibility import extract_structured_requirements
    pages = [
        {"page": i, "is_ocr": True, "text": f"एक कार्य wo {amount} लाख (रू0 पच्चीस लाख) या दो अलग-अलग कार्य 15-15 लाख।"}
        for i, amount in enumerate(["2500", "25.00"], 1)
    ]
    result = extract_structured_requirements(pages, document_id="bid")
    assert any("2500" in note for note in result["review_notes"])
    group, = result["eligibility_requirements"]
    assert group["source"]["page"] == 2
    assert group["operator"] == "OR"
    assert group["alternatives"][0]["minimum_value_each_inr"] == 2500000
