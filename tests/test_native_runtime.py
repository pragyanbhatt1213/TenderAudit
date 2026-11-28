import os

import pytest

from tender_extraction.native_runtime import (
    configure_huggingface_offline_defaults,
    configure_native_thread_defaults,
    load_huggingface_model,
)


def test_native_thread_defaults_are_set_without_overriding_user_values(monkeypatch):
    monkeypatch.delenv("KMP_DUPLICATE_LIB_OK", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    configure_native_thread_defaults()

    assert os.environ["KMP_DUPLICATE_LIB_OK"] == "TRUE"
    assert os.environ["OMP_NUM_THREADS"] == "4"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "4"

    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    configure_native_thread_defaults()
    assert os.environ["OMP_NUM_THREADS"] == "2"


def test_huggingface_offline_defaults_preserve_explicit_settings(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)

    configure_huggingface_offline_defaults()

    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    configure_huggingface_offline_defaults()
    assert os.environ["HF_HUB_OFFLINE"] == "0"


def test_huggingface_loader_retries_online_only_after_cache_miss(monkeypatch):
    class LocalEntryNotFoundError(Exception):
        pass

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    calls = []

    def loader(*, local_files_only):
        calls.append((local_files_only, os.environ["HF_HUB_OFFLINE"]))
        if local_files_only:
            raise LocalEntryNotFoundError("model missing from cache")
        return "loaded model"

    assert load_huggingface_model(loader) == "loaded model"
    assert calls == [(True, "1"), (False, "0")]
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"


def test_huggingface_loader_does_not_retry_other_errors(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    calls = []

    def loader(*, local_files_only):
        calls.append(local_files_only)
        raise ValueError("invalid model configuration")

    with pytest.raises(ValueError, match="invalid model configuration"):
        load_huggingface_model(loader)
    assert calls == [True]
