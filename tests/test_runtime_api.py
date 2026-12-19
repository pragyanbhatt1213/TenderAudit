from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from tender_extraction import extraction
from tender_extraction.config import config

config_module = importlib.import_module("tender_extraction.config")


def test_old_cached_score_is_recomputed_under_current_policy(monkeypatch, tmp_path):
    import json
    from api import main

    monkeypatch.setattr(main, "OUTPUT_DIR", tmp_path)
    profile = {
        "company_name": "Test bidder",
        "avg_annual_turnover_3yr": 100,
        "years_of_experience": 3,
        "is_configured": True,
    }
    extraction_path = tmp_path / "legacy.json"
    extraction_path.write_text("{}")
    monkeypatch.setattr(main, "_load_company_profile", lambda: profile)
    monkeypatch.setitem(main.jobs, "legacy", {"status": "done", "result_path": str(extraction_path)})
    old_score = {"eligibility_status": "ELIGIBLE", "match_score": 100}
    cache = tmp_path / "legacy_score.json"
    cache.write_text(json.dumps({"scores": {main._profile_hash(profile): old_score}}))

    client = TestClient(main.app)
    response = client.post("/jobs/legacy/score")
    assert response.status_code == 200
    current = response.json()
    assert current["eligibility_status"] == "CONDITIONAL"
    assert current["match_score"] is None
    assert client.get("/jobs/legacy/score").json() == current


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("gemini", "gemini"),
        ("openai", "openai"),
        ("local_gpu", "local_gpu"),
        ("local_cpu", "local_cpu"),
        ("local", "local_gpu"),
    ],
)
def test_explicit_runtime_provider_resolution(monkeypatch, mode, expected):
    monkeypatch.setattr(config.llm, "provider", mode)
    monkeypatch.setattr(extraction, "llama_supports_gpu_offload", lambda: True)
    monkeypatch.setattr(config_module, "_session_api_keys", {
        "gemini": "session-gemini-key",
        "openai": "session-openai-key",
    })

    assert extraction.resolve_llm_backend() == expected


def test_explicit_cloud_provider_requires_a_key(monkeypatch):
    monkeypatch.setattr(config.llm, "provider", "gemini")
    monkeypatch.setattr(config_module, "_session_api_keys", {})
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="requires an API key"):
        extraction.resolve_llm_backend()


@pytest.mark.parametrize(
    ("gemini_key", "openai_key", "gpu_supported", "expected"),
    [
        ("gemini-session-key", "openai-session-key", True, "gemini"),
        (None, "openai-session-key", True, "openai"),
        (None, None, True, "local_gpu"),
        (None, None, False, "local_cpu"),
    ],
)
def test_auto_runtime_provider_resolution(
    monkeypatch,
    gemini_key,
    openai_key,
    gpu_supported,
    expected,
):
    monkeypatch.setattr(config.llm, "provider", "auto")
    monkeypatch.setattr(extraction, "llama_supports_gpu_offload", lambda: gpu_supported)
    session_keys = {}
    if gemini_key:
        session_keys["gemini"] = gemini_key
    if openai_key:
        session_keys["openai"] = openai_key
    monkeypatch.setattr(config_module, "_session_api_keys", session_keys)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    assert extraction.resolve_llm_backend() == expected


def test_runtime_api_masks_session_key_and_never_returns_it(monkeypatch):
    from api import main as api_main

    monkeypatch.setattr(config.llm, "provider", "auto")
    monkeypatch.setattr(config_module, "_session_api_keys", {})
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    client = TestClient(api_main.app)
    secret = "session-only-test-key"
    response = client.post(
        "/api/runtime",
        json={
            "mode": "gemini",
            "cloud_provider": "gemini",
            "api_key": secret,
        },
    )

    assert response.status_code == 200
    assert response.json()["mode"] == "gemini"
    assert response.json()["api_key"] == "****"
    assert secret not in response.text

    get_response = client.get("/runtime")
    assert get_response.status_code == 200
    assert get_response.json()["has_gemini_key"] is True
    assert get_response.json()["api_key"] == "****"
    assert secret not in get_response.text


def test_runtime_api_rejects_cloud_mode_without_key(monkeypatch):
    from api import main as api_main

    monkeypatch.setattr(config.llm, "provider", "auto")
    monkeypatch.setattr(config_module, "_session_api_keys", {})
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    response = TestClient(api_main.app).post(
        "/runtime",
        json={"mode": "gemini", "cloud_provider": "gemini"},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Gemini mode requires an API key."


def test_openai_completion_requests_json_without_returning_the_key(monkeypatch):
    import openai

    calls = {}

    class FakeOpenAI:
        def __init__(self, *, api_key, timeout):
            calls["api_key"] = api_key
            calls["timeout"] = timeout
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self.create)
            )

        def create(self, **kwargs):
            calls["request"] = kwargs
            return SimpleNamespace(
                choices=[SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content='{"ok": true}'),
                )]
            )

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    secret = "openai-session-secret"
    response = extraction._CloudLLM("openai", secret)(
        "prompt",
        max_tokens=50,
        temperature=0.1,
    )

    assert response["choices"][0]["text"] == '{"ok": true}'
    assert calls["api_key"] == secret
    assert calls["request"]["response_format"] == {"type": "json_object"}
    assert secret not in repr(response)


def test_gemini_completion_uses_json_mime_type(monkeypatch):
    from google import genai

    calls = {}

    class FakeClient:
        def __init__(self, *, api_key, http_options):
            calls["api_key"] = api_key
            calls["timeout"] = http_options.timeout
            self.models = SimpleNamespace(generate_content=self.generate_content)

        def generate_content(self, **kwargs):
            calls["request"] = kwargs
            return SimpleNamespace(
                candidates=[SimpleNamespace(finish_reason="STOP")],
                text='{"ok": true}',
            )

    monkeypatch.setattr(genai, "Client", FakeClient)
    secret = "gemini-session-secret"
    response = extraction._CloudLLM("gemini", secret)(
        "prompt",
        max_tokens=50,
        temperature=0.1,
    )

    assert response["choices"][0]["text"] == '{"ok": true}'
    assert calls["request"]["config"]["response_mime_type"] == "application/json"
    assert secret not in repr(response)
