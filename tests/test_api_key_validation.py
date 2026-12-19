"""
tests/test_api_key_validation.py
=================================
Tests for Task 1: placeholder API-key detection and provider-selection behaviour.

All tests are fully isolated — no real credentials are used or required.
Monkeypatching controls environment variables and session-key state so that
the live .env file does not influence outcomes.

Security note: no real API-key values appear anywhere in this file.
"""
from __future__ import annotations

import importlib
import os

import pytest

import tender_extraction.config as config_module
from tender_extraction.config import is_valid_api_key, get_runtime_api_key, has_runtime_api_key
from tender_extraction import extraction


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove cloud-provider env vars so tests are not affected by .env."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def _clear_session_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the shared session-key dict with an empty one."""
    monkeypatch.setattr(config_module, "_session_api_keys", {})


def _isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    _clear_session_keys(monkeypatch)


# ---------------------------------------------------------------------------
# Section 1 — is_valid_api_key: unit tests for the validation function itself
# ---------------------------------------------------------------------------

class TestIsValidApiKey:
    """Direct tests of the low-level validation predicate."""

    def test_none_is_invalid(self):
        assert is_valid_api_key(None) is False

    def test_empty_string_is_invalid(self):
        assert is_valid_api_key("") is False

    def test_whitespace_only_is_invalid(self):
        assert is_valid_api_key("   ") is False
        assert is_valid_api_key("\t\n") is False

    # --- Known placeholder values (all must be invalid) ---

    @pytest.mark.parametrize("placeholder", [
        "your key",
        "your_key",
        "your api key",
        "your_api_key",
        "your-api-key",
        "your_api_key_here",
        "your-api-key-here",
        "yourkey",
        "yourapikey",
        "replace me",
        "replace_me",
        "replaceme",
        "changeme",
        "change me",
        "change_me",
        "example",
        "example_key",
        "example-key",
        "examplekey",
        "test key",
        "test_key",
        "testkey",
        "dummy",
        "dummy_key",
        "dummykey",
        "null",
        "none",
        "undefined",
        "insert key here",
        "insert_key_here",
        "<your key>",
        "<your_key>",
        "<api_key>",
        "<apikey>",
        "api_key",
        "apikey",
        "key",
        "secret",
        "token",
        "placeholder",
    ])
    def test_known_placeholder_is_invalid(self, placeholder: str):
        assert is_valid_api_key(placeholder) is False, (
            f"Expected {placeholder!r} to be invalid but it was accepted"
        )

    def test_case_insensitive_placeholder_detection(self):
        """Placeholders are matched case-insensitively."""
        assert is_valid_api_key("YOUR KEY") is False
        assert is_valid_api_key("YOUR_API_KEY") is False
        assert is_valid_api_key("REPLACE_ME") is False
        assert is_valid_api_key("CHANGEME") is False
        assert is_valid_api_key("NULL") is False
        assert is_valid_api_key("NONE") is False
        assert is_valid_api_key("DUMMY") is False
        assert is_valid_api_key("PLACEHOLDER") is False
        assert is_valid_api_key("Test_Key") is False

    def test_quoted_placeholder_is_stripped_and_rejected(self):
        """python-dotenv strips surrounding quotes; we also handle them."""
        assert is_valid_api_key('"your key"') is False
        assert is_valid_api_key("'your key'") is False
        assert is_valid_api_key('"REPLACE_ME"') is False
        assert is_valid_api_key("  'dummy'  ") is False

    def test_whitespace_padded_placeholder_is_rejected(self):
        assert is_valid_api_key("  your key  ") is False
        assert is_valid_api_key("\tnull\n") is False

    # --- Legitimate (non-placeholder) keys must be accepted ---

    def test_realistic_gemini_format_key_is_valid(self):
        # Gemini API keys look like "AIzaSy..." (39 chars, mixed alnum + hyphen)
        assert is_valid_api_key("AIzaSy" + "Ab9" * 11) is True

    def test_realistic_openai_format_key_is_valid(self):
        # OpenAI keys look like "sk-..." followed by many characters
        assert is_valid_api_key("sk-" + "Bx2" * 11) is True

    def test_opaque_alphanumeric_key_is_valid(self):
        assert is_valid_api_key("xK9mP2nQ7rT4vW1uY6zA") is True

    def test_key_containing_placeholder_word_as_substring_is_valid(self):
        """A real key that happens to contain a placeholder word must not be rejected.

        We use exact matching, not substring matching, so a 40-character key
        whose 10-character suffix is 'example123' is still valid because the
        full normalised value is not in the placeholder set.
        """
        assert is_valid_api_key("AIzaSy_notaplaceholder_example123") is True
        assert is_valid_api_key("sk-prod-key-nullify-data-abc123") is True
        assert is_valid_api_key("token-abc123-secure") is True

    def test_quoted_real_key_is_valid(self):
        """Surrounding quotes are stripped before checking."""
        assert is_valid_api_key('"AIzaSyAbcDef1234567890"') is True
        assert is_valid_api_key("'sk-abc123DEF456'") is True


# ---------------------------------------------------------------------------
# Section 2 — get_runtime_api_key: integration with env vars and session keys
# ---------------------------------------------------------------------------

class TestGetRuntimeApiKey:
    """Tests for get_runtime_api_key — the function callers actually use."""

    def test_placeholder_env_var_returns_none(self, monkeypatch):
        """The .env placeholder 'your key' must be suppressed."""
        _clear_session_keys(monkeypatch)
        monkeypatch.setenv("GEMINI_API_KEY", "your key")
        assert get_runtime_api_key("gemini") is None

    def test_empty_env_var_returns_none(self, monkeypatch):
        _clear_session_keys(monkeypatch)
        monkeypatch.setenv("GEMINI_API_KEY", "")
        assert get_runtime_api_key("gemini") is None

    def test_whitespace_env_var_returns_none(self, monkeypatch):
        _clear_session_keys(monkeypatch)
        monkeypatch.setenv("GEMINI_API_KEY", "   ")
        assert get_runtime_api_key("gemini") is None

    def test_valid_gemini_env_var_is_returned(self, monkeypatch):
        _clear_session_keys(monkeypatch)
        monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyAbcDef1234567890")
        result = get_runtime_api_key("gemini")
        assert result == "AIzaSyAbcDef1234567890"

    def test_valid_openai_env_var_is_returned(self, monkeypatch):
        _clear_session_keys(monkeypatch)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-abc123DEF456ghi789JKL")
        result = get_runtime_api_key("openai")
        assert result == "sk-abc123DEF456ghi789JKL"

    def test_placeholder_openai_env_var_returns_none(self, monkeypatch):
        _clear_session_keys(monkeypatch)
        monkeypatch.setenv("OPENAI_API_KEY", "replace_me")
        assert get_runtime_api_key("openai") is None

    def test_valid_session_key_takes_priority_over_env(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "env-gemini-key-123")
        monkeypatch.setattr(config_module, "_session_api_keys",
                            {"gemini": "session-gemini-key-456"})
        result = get_runtime_api_key("gemini")
        assert result == "session-gemini-key-456"

    def test_placeholder_session_key_falls_through_to_env(self, monkeypatch):
        """If the session key is a placeholder but env key is valid, use env."""
        monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyRealKey1234567890")
        monkeypatch.setattr(config_module, "_session_api_keys",
                            {"gemini": "dummy"})
        # 'dummy' is a placeholder → invalid; env key should be used
        result = get_runtime_api_key("gemini")
        assert result == "AIzaSyRealKey1234567890"

    def test_unknown_provider_returns_none(self, monkeypatch):
        _isolate(monkeypatch)
        assert get_runtime_api_key("anthropic") is None
        assert get_runtime_api_key("") is None

    def test_has_runtime_api_key_false_for_placeholder(self, monkeypatch):
        _clear_session_keys(monkeypatch)
        monkeypatch.setenv("GEMINI_API_KEY", "your key")
        assert has_runtime_api_key("gemini") is False

    def test_has_runtime_api_key_true_for_valid_key(self, monkeypatch):
        _clear_session_keys(monkeypatch)
        monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyAbcDef1234567890")
        assert has_runtime_api_key("gemini") is True

    def test_quoted_env_value_is_stripped_before_validation(self, monkeypatch):
        """python-dotenv may leave quotes on Windows; we strip them."""
        _clear_session_keys(monkeypatch)
        # Simulate dotenv leaving surrounding double quotes
        monkeypatch.setenv("GEMINI_API_KEY", '"AIzaSyAbcDef1234567890"')
        result = get_runtime_api_key("gemini")
        assert result == "AIzaSyAbcDef1234567890"


# ---------------------------------------------------------------------------
# Section 3 — Provider selection (resolve_llm_backend)
# ---------------------------------------------------------------------------

class TestProviderSelection:
    """Tests for automatic and explicit provider selection."""

    # --- Automatic selection ---

    def test_auto_uses_local_when_both_cloud_keys_are_placeholder(self, monkeypatch):
        """Core regression: .env placeholder must not trigger cloud routing."""
        _isolate(monkeypatch)
        monkeypatch.setenv("GEMINI_API_KEY", "your key")
        monkeypatch.setenv("OPENAI_API_KEY", "replace_me")
        monkeypatch.setattr(config_module.config.llm, "provider", "auto")
        monkeypatch.setattr(extraction, "llama_supports_gpu_offload", lambda: False)
        assert extraction.resolve_llm_backend() == "local_cpu"

    def test_auto_uses_local_cpu_when_no_cloud_keys_and_no_gpu(self, monkeypatch):
        _isolate(monkeypatch)
        monkeypatch.setattr(config_module.config.llm, "provider", "auto")
        monkeypatch.setattr(extraction, "llama_supports_gpu_offload", lambda: False)
        assert extraction.resolve_llm_backend() == "local_cpu"

    def test_auto_uses_local_gpu_when_no_cloud_keys_and_gpu_available(self, monkeypatch):
        _isolate(monkeypatch)
        monkeypatch.setattr(config_module.config.llm, "provider", "auto")
        monkeypatch.setattr(extraction, "llama_supports_gpu_offload", lambda: True)
        assert extraction.resolve_llm_backend() == "local_gpu"

    def test_auto_uses_gemini_when_valid_gemini_key_present(self, monkeypatch):
        _isolate(monkeypatch)
        monkeypatch.setattr(config_module, "_session_api_keys",
                            {"gemini": "AIzaSyRealGeminiKey1234"})
        monkeypatch.setattr(config_module.config.llm, "provider", "auto")
        monkeypatch.setattr(extraction, "llama_supports_gpu_offload", lambda: True)
        assert extraction.resolve_llm_backend() == "gemini"

    def test_auto_uses_openai_when_only_openai_key_valid(self, monkeypatch):
        _isolate(monkeypatch)
        monkeypatch.setattr(config_module, "_session_api_keys",
                            {"openai": "sk-RealOpenAIKey1234567890"})
        monkeypatch.setattr(config_module.config.llm, "provider", "auto")
        monkeypatch.setattr(extraction, "llama_supports_gpu_offload", lambda: True)
        assert extraction.resolve_llm_backend() == "openai"

    def test_auto_gemini_placeholder_falls_through_to_openai(self, monkeypatch):
        """Placeholder Gemini key; valid OpenAI key → openai selected."""
        _clear_env(monkeypatch)
        monkeypatch.setenv("GEMINI_API_KEY", "dummy")
        monkeypatch.setattr(config_module, "_session_api_keys",
                            {"openai": "sk-RealOpenAIKey1234567890"})
        monkeypatch.setattr(config_module.config.llm, "provider", "auto")
        monkeypatch.setattr(extraction, "llama_supports_gpu_offload", lambda: True)
        assert extraction.resolve_llm_backend() == "openai"

    def test_auto_openai_placeholder_falls_through_to_local(self, monkeypatch):
        """Valid Gemini key; placeholder OpenAI → gemini still selected first."""
        _clear_env(monkeypatch)
        monkeypatch.setattr(config_module, "_session_api_keys",
                            {"gemini": "AIzaSyRealKey", "openai": "null"})
        monkeypatch.setattr(config_module.config.llm, "provider", "auto")
        monkeypatch.setattr(extraction, "llama_supports_gpu_offload", lambda: True)
        # Gemini key is valid → gemini is selected first (existing priority)
        assert extraction.resolve_llm_backend() == "gemini"

    # --- Explicit provider selection ---

    def test_explicit_gemini_with_valid_key_works(self, monkeypatch):
        _isolate(monkeypatch)
        monkeypatch.setattr(config_module, "_session_api_keys",
                            {"gemini": "AIzaSyRealGeminiKey1234"})
        monkeypatch.setattr(config_module.config.llm, "provider", "gemini")
        assert extraction.resolve_llm_backend() == "gemini"

    def test_explicit_gemini_with_no_key_raises(self, monkeypatch):
        """Explicit cloud provider without a configured key must raise."""
        _isolate(monkeypatch)
        monkeypatch.setattr(config_module.config.llm, "provider", "gemini")
        with pytest.raises(RuntimeError, match="requires an API key"):
            extraction.resolve_llm_backend()

    def test_explicit_gemini_with_placeholder_key_raises(self, monkeypatch):
        """Explicit gemini mode with a placeholder env key must raise,
        not silently pretend it is configured."""
        _clear_session_keys(monkeypatch)
        monkeypatch.setenv("GEMINI_API_KEY", "your key")
        monkeypatch.setattr(config_module.config.llm, "provider", "gemini")
        with pytest.raises(RuntimeError, match="requires an API key"):
            extraction.resolve_llm_backend()

    def test_explicit_openai_with_placeholder_key_raises(self, monkeypatch):
        _clear_session_keys(monkeypatch)
        monkeypatch.setenv("OPENAI_API_KEY", "replace_me")
        monkeypatch.setattr(config_module.config.llm, "provider", "openai")
        with pytest.raises(RuntimeError, match="requires an API key"):
            extraction.resolve_llm_backend()

    def test_local_fallback_when_both_cloud_keys_invalid(self, monkeypatch):
        """With both keys invalid, local mode (auto) works without raising."""
        _isolate(monkeypatch)
        monkeypatch.setenv("GEMINI_API_KEY", "dummy")
        monkeypatch.setenv("OPENAI_API_KEY", "null")
        monkeypatch.setattr(config_module.config.llm, "provider", "auto")
        monkeypatch.setattr(extraction, "llama_supports_gpu_offload", lambda: False)
        result = extraction.resolve_llm_backend(require_credentials=False)
        assert result == "local_cpu"

    # --- require_credentials=False (used by get_runtime_status) ---

    def test_no_credentials_check_does_not_raise_for_explicit_cloud(self, monkeypatch):
        """get_runtime_status calls resolve_llm_backend(require_credentials=False)."""
        _isolate(monkeypatch)
        monkeypatch.setattr(config_module.config.llm, "provider", "gemini")
        # Should not raise even without a key
        result = extraction.resolve_llm_backend(require_credentials=False)
        assert result == "gemini"


# ---------------------------------------------------------------------------
# Section 4 — configure_runtime with placeholder keys
# ---------------------------------------------------------------------------

class TestConfigureRuntime:
    """configure_runtime must not store placeholder session keys."""

    @pytest.fixture(autouse=True)
    def restore_provider(self, monkeypatch):
        # configure_runtime mutates process state, including on invalid keys.
        monkeypatch.setattr(config_module.config.llm, "provider", "auto")

    def test_configure_runtime_stores_valid_key(self, monkeypatch):
        _isolate(monkeypatch)
        session_keys: dict = {}
        monkeypatch.setattr(config_module, "_session_api_keys", session_keys)
        config_module.configure_runtime(
            "gemini",
            cloud_provider="gemini",
            api_key="AIzaSyRealKey1234",
        )
        assert session_keys.get("gemini") == "AIzaSyRealKey1234"

    def test_configure_runtime_ignores_placeholder_key(self, monkeypatch):
        """A placeholder key passed to configure_runtime must not be stored."""
        _isolate(monkeypatch)
        session_keys: dict = {}
        monkeypatch.setattr(config_module, "_session_api_keys", session_keys)
        config_module.configure_runtime(
            "gemini",
            cloud_provider="gemini",
            api_key="your key",
        )
        # Mode is updated, but no key stored
        assert config_module.config.llm.provider == "gemini"
        assert "gemini" not in session_keys

    def test_configure_runtime_strips_quotes_from_valid_key(self, monkeypatch):
        """Keys stored in the session should not carry surrounding quote chars."""
        _isolate(monkeypatch)
        session_keys: dict = {}
        monkeypatch.setattr(config_module, "_session_api_keys", session_keys)
        config_module.configure_runtime(
            "gemini",
            cloud_provider="gemini",
            api_key='"AIzaSyRealKey1234"',
        )
        assert session_keys.get("gemini") == "AIzaSyRealKey1234"

    def test_configure_runtime_ignores_null_placeholder(self, monkeypatch):
        _isolate(monkeypatch)
        session_keys: dict = {}
        monkeypatch.setattr(config_module, "_session_api_keys", session_keys)
        config_module.configure_runtime(
            "openai",
            cloud_provider="openai",
            api_key="null",
        )
        assert "openai" not in session_keys
