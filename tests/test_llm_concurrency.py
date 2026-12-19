"""
tests/test_llm_concurrency.py
==============================
Tests for Task 2: LLM inference lock lifecycle, timeout behaviour, and
concurrency safety.

All tests use mocked LLM functions — no real model or external API is
required.  threading.Event objects make thread-ordering deterministic
without relying on arbitrary sleep() calls.

Design notes
------------
* ``_llm_inference_lock`` must be released by the daemon worker's
  finally-block after inference completes (or errors).  A caller timeout
  does NOT release the lock; the worker retains exclusive ownership until
  it finishes.
* ``_inference_running`` (the new threading.Event) is set when the worker
  starts and cleared when the worker's finally-block runs (just before
  the lock is released).  This lets callers distinguish "inference is in
  progress" from "lock is free".
* No test forcibly releases a lock that an active worker holds.
"""
from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from tender_extraction import extraction
from tender_extraction.config import config


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def reset_inference_state():
    """Ensure the inference lock and event are in a clean state before and
    after every test.  If a previous test left the lock held or the event
    set (e.g. due to a test bug), subsequent tests would be broken.
    """
    # Pre-test cleanup
    if extraction._llm_inference_lock.locked():
        # We cannot safely release a lock we don't own. If it is locked here
        # it means a previous test leaked it. Acquire with a short timeout
        # to unblock — if inference is genuinely running this may take a
        # moment.
        acquired = extraction._llm_inference_lock.acquire(timeout=5)
        if acquired:
            extraction._llm_inference_lock.release()
    extraction._inference_running.clear()

    yield

    # Post-test cleanup — same logic
    if extraction._llm_inference_lock.locked():
        acquired = extraction._llm_inference_lock.acquire(timeout=5)
        if acquired:
            extraction._llm_inference_lock.release()
    extraction._inference_running.clear()


@pytest.fixture()
def fast_timeout(monkeypatch):
    """Set a short timeout so tests do not need to wait long."""
    monkeypatch.setattr(config.llm, "timeout_seconds", 0.3)
    monkeypatch.setattr(config.llm, "max_retries", 1)


def _instant_model(prompt: str, **kwargs) -> dict[str, Any]:
    """Synchronous model that completes immediately."""
    return {"choices": [{"finish_reason": "stop", "text": '{"ok": true}'}]}


def _error_model(prompt: str, **kwargs) -> dict[str, Any]:
    raise RuntimeError("Model internal error")


# ---------------------------------------------------------------------------
# Section 1 — Basic behaviour
# ---------------------------------------------------------------------------

class TestBasicBehaviour:

    def test_successful_inference_returns_expected_text(self, fast_timeout):
        result = extraction._call_llm(_instant_model, "prompt", "basic")
        assert result == '{"ok": true}'

    def test_inference_exception_propagates(self, fast_timeout):
        with pytest.raises(RuntimeError, match="Model internal error"):
            extraction._call_llm(_error_model, "prompt", "error test")

    def test_lock_is_free_after_successful_inference(self, fast_timeout):
        extraction._call_llm(_instant_model, "prompt", "lock check")
        # Lock must be acquirable immediately after a successful call
        acquired = extraction._llm_inference_lock.acquire(timeout=0.5)
        assert acquired, "Lock should be free after successful inference"
        extraction._llm_inference_lock.release()

    def test_lock_is_free_after_inference_exception(self, fast_timeout):
        try:
            extraction._call_llm(_error_model, "prompt", "error lock check")
        except RuntimeError:
            pass
        acquired = extraction._llm_inference_lock.acquire(timeout=0.5)
        assert acquired, "Lock should be free after a model exception"
        extraction._llm_inference_lock.release()

    def test_inference_running_flag_is_clear_after_success(self, fast_timeout):
        extraction._call_llm(_instant_model, "prompt", "flag check")
        assert not extraction._inference_running.is_set(), (
            "_inference_running should be cleared after successful inference"
        )

    def test_inference_running_flag_is_clear_after_exception(self, fast_timeout):
        try:
            extraction._call_llm(_error_model, "prompt", "flag error check")
        except RuntimeError:
            pass
        assert not extraction._inference_running.is_set(), (
            "_inference_running should be cleared after a model exception"
        )


# ---------------------------------------------------------------------------
# Section 2 — Timeout behaviour
# ---------------------------------------------------------------------------

class TestTimeoutBehaviour:

    def test_inference_completing_within_timeout_succeeds(self, monkeypatch):
        monkeypatch.setattr(config.llm, "timeout_seconds", 2.0)
        monkeypatch.setattr(config.llm, "max_retries", 1)
        result = extraction._call_llm(_instant_model, "prompt", "within budget")
        assert result == '{"ok": true}'

    def test_slow_inference_raises_timeout_error(self, monkeypatch):
        monkeypatch.setattr(config.llm, "timeout_seconds", 0.15)
        monkeypatch.setattr(config.llm, "max_retries", 1)

        inference_started = threading.Event()
        release_inference = threading.Event()

        def slow_model(prompt, **kwargs):
            inference_started.set()
            release_inference.wait(timeout=5)
            return {"choices": [{"finish_reason": "stop", "text": "{}"}]}

        try:
            with pytest.raises(TimeoutError, match="timed out"):
                extraction._call_llm(slow_model, "prompt", "slow test")
            assert inference_started.is_set()
        finally:
            release_inference.set()

        # Allow daemon thread to finish
        time.sleep(0.3)

    def test_caller_timeout_does_not_release_lock_while_inference_runs(
        self, monkeypatch
    ):
        """The lock must remain held by the daemon thread after caller timeout.

        Specifically: after the caller raises TimeoutError, the lock must
        still be locked (inference is ongoing).  Only after inference
        completes should the lock become free.
        """
        monkeypatch.setattr(config.llm, "timeout_seconds", 0.1)
        monkeypatch.setattr(config.llm, "max_retries", 1)

        inference_started = threading.Event()
        release_inference = threading.Event()

        def slow_model(prompt, **kwargs):
            inference_started.set()
            release_inference.wait(timeout=5)
            return {"choices": [{"finish_reason": "stop", "text": "{}"}]}

        try:
            with pytest.raises(TimeoutError):
                extraction._call_llm(slow_model, "prompt", "lock retention")

            # Inference is still running — lock must still be held
            assert extraction._llm_inference_lock.locked(), (
                "Lock must remain held while inference is running after caller timeout"
            )
            assert extraction._inference_running.is_set(), (
                "_inference_running must remain set while inference is running"
            )
        finally:
            release_inference.set()

        # Allow daemon thread to finish and release the lock
        time.sleep(0.3)
        assert not extraction._llm_inference_lock.locked(), (
            "Lock must be released once inference completes"
        )

    def test_lock_becomes_available_after_inference_finishes(self, monkeypatch):
        monkeypatch.setattr(config.llm, "timeout_seconds", 0.1)
        monkeypatch.setattr(config.llm, "max_retries", 1)

        inference_started = threading.Event()
        release_inference = threading.Event()

        def slow_model(prompt, **kwargs):
            inference_started.set()
            release_inference.wait(timeout=5)
            return {"choices": [{"finish_reason": "stop", "text": "{}"}]}

        try:
            with pytest.raises(TimeoutError):
                extraction._call_llm(slow_model, "prompt", "recovery test")
        finally:
            release_inference.set()

        # Give the daemon thread time to finish
        time.sleep(0.3)
        acquired = extraction._llm_inference_lock.acquire(timeout=1.0)
        assert acquired, "Lock must be acquirable once inference has completed"
        extraction._llm_inference_lock.release()

    def test_subsequent_request_succeeds_after_previous_inference_completes(
        self, monkeypatch
    ):
        monkeypatch.setattr(config.llm, "timeout_seconds", 0.1)
        monkeypatch.setattr(config.llm, "max_retries", 1)

        inference_started = threading.Event()
        release_inference = threading.Event()

        def slow_then_fast(prompt, **kwargs):
            if not inference_started.is_set():
                inference_started.set()
                release_inference.wait(timeout=5)
            return {"choices": [{"finish_reason": "stop", "text": '{"ok": true}'}]}

        # First call: times out
        try:
            with pytest.raises(TimeoutError):
                extraction._call_llm(slow_then_fast, "prompt", "first call")
        finally:
            release_inference.set()

        # Allow daemon thread to finish and release lock
        time.sleep(0.3)

        # Second call: now there is a generous timeout; should succeed
        monkeypatch.setattr(config.llm, "timeout_seconds", 2.0)
        result = extraction._call_llm(_instant_model, "prompt", "second call")
        assert result == '{"ok": true}'

    def test_lock_wait_timeout_does_not_start_new_worker(self, monkeypatch):
        """When waiting for the lock times out, no new inference worker is started.

        We test the new fast-path: if _inference_running is set when _call_llm
        is entered, it immediately raises TimeoutError without starting a worker.
        """
        monkeypatch.setattr(config.llm, "timeout_seconds", 0.1)
        monkeypatch.setattr(config.llm, "max_retries", 1)

        inference_started = threading.Event()
        release_inference = threading.Event()
        call_count = [0]

        def counting_model(prompt, **kwargs):
            call_count[0] += 1
            inference_started.set()
            release_inference.wait(timeout=5)
            return {"choices": [{"finish_reason": "stop", "text": "{}"}]}

        # First call: times out
        try:
            with pytest.raises(TimeoutError):
                extraction._call_llm(counting_model, "prompt", "first")
            assert inference_started.is_set()
        finally:
            pass  # Do NOT release yet — inference is still running

        worker_count_after_first = threading.active_count()

        # Second call while inference is still running: should fast-fail
        # and must NOT start a second worker
        with pytest.raises(TimeoutError, match="already in progress|waiting for the local model lock"):
            extraction._call_llm(counting_model, "prompt", "second")

        assert call_count[0] == 1, (
            "The model should only have been called once — the second call "
            "must not start a new inference worker"
        )
        assert threading.active_count() <= worker_count_after_first + 1, (
            "No additional worker threads should have been created"
        )

        release_inference.set()
        time.sleep(0.3)


# ---------------------------------------------------------------------------
# Section 3 — Concurrency safety
# ---------------------------------------------------------------------------

class TestConcurrencySafety:

    def test_concurrent_requests_do_not_overlap(self, monkeypatch):
        """Two threads calling _call_llm must not run inference simultaneously.

        We track the maximum number of concurrent inference executions.
        It must never exceed 1.
        """
        monkeypatch.setattr(config.llm, "timeout_seconds", 5.0)
        monkeypatch.setattr(config.llm, "max_retries", 1)

        concurrent_count = [0]
        max_concurrent = [0]
        count_lock = threading.Lock()

        def tracking_model(prompt, **kwargs):
            with count_lock:
                concurrent_count[0] += 1
                if concurrent_count[0] > max_concurrent[0]:
                    max_concurrent[0] = concurrent_count[0]
            time.sleep(0.05)  # simulate brief inference
            with count_lock:
                concurrent_count[0] -= 1
            return {"choices": [{"finish_reason": "stop", "text": "{}"}]}

        results = []
        errors = []

        def run():
            try:
                r = extraction._call_llm(tracking_model, "prompt", "concurrent")
                results.append(r)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=run) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)

        assert max_concurrent[0] == 1, (
            f"At most 1 inference should run simultaneously, got {max_concurrent[0]}"
        )

    def test_exception_does_not_leave_model_permanently_locked(self, monkeypatch):
        """After a model exception, subsequent callers should not block indefinitely."""
        monkeypatch.setattr(config.llm, "timeout_seconds", 2.0)
        monkeypatch.setattr(config.llm, "max_retries", 1)

        with pytest.raises(RuntimeError, match="Model internal error"):
            extraction._call_llm(_error_model, "prompt", "error")

        # Must be able to call again successfully
        result = extraction._call_llm(_instant_model, "prompt", "recovery")
        assert result == '{"ok": true}'

    def test_repeated_timeouts_do_not_accumulate_threads(self, monkeypatch):
        """Multiple successive callers timing out must not create a pile of threads.

        With the new fast-path check (_inference_running), callers that arrive
        while inference is running are rejected immediately without creating a
        new worker.  After the first inference finishes, subsequent callers can
        proceed normally.
        """
        monkeypatch.setattr(config.llm, "timeout_seconds", 0.1)
        monkeypatch.setattr(config.llm, "max_retries", 1)

        release_inference = threading.Event()

        def blocking_model(prompt, **kwargs):
            release_inference.wait(timeout=10)
            return {"choices": [{"finish_reason": "stop", "text": "{}"}]}

        initial_threads = threading.active_count()

        # First call times out (inference still running)
        try:
            with pytest.raises(TimeoutError):
                extraction._call_llm(blocking_model, "prompt", "t1")
        except Exception:
            pass

        # Several more calls while inference is running: fast-fail, no new threads
        for i in range(4):
            try:
                extraction._call_llm(blocking_model, "prompt", f"t{i+2}")
            except TimeoutError:
                pass

        threads_during_inference = threading.active_count()
        # At most: initial + 1 inference daemon thread
        assert threads_during_inference <= initial_threads + 2, (
            f"Thread count should not grow unboundedly: "
            f"initial={initial_threads}, during={threads_during_inference}"
        )

        # Release the first inference
        release_inference.set()
        time.sleep(0.3)

        final_threads = threading.active_count()
        assert final_threads <= initial_threads + 1, (
            f"Thread count should return to near-baseline after inference: "
            f"initial={initial_threads}, final={final_threads}"
        )

    def test_concurrent_requests_cannot_cause_model_reinitialization(
        self, monkeypatch, tmp_path
    ):
        """Model initialization must not run while inference is in progress.

        load_model() uses _llm_lock (separate from _llm_inference_lock).
        This test verifies that the two locks do not cause a deadlock and
        that reinit is blocked until after inference completes.
        """
        import sys
        from types import ModuleType, SimpleNamespace

        monkeypatch.setattr(config.llm, "timeout_seconds", 5.0)
        monkeypatch.setattr(config.llm, "max_retries", 1)

        init_count = [0]
        inference_started = threading.Event()
        release_inference = threading.Event()

        class FakeLlama:
            def __init__(self, **kwargs):
                init_count[0] += 1

            def __call__(self, prompt, **kwargs):
                inference_started.set()
                release_inference.wait(timeout=5)
                return {"choices": [{"finish_reason": "stop", "text": "{}"}]}

        llama_module = ModuleType("llama_cpp")
        setattr(llama_module, "Llama", FakeLlama)
        setattr(llama_module, "llama_cpp",
                SimpleNamespace(llama_supports_gpu_offload=lambda: False))

        model_path = tmp_path / "fake.gguf"
        model_path.write_bytes(b"test")
        monkeypatch.setitem(sys.modules, "llama_cpp", llama_module)
        monkeypatch.setattr(extraction, "_llm_instance", None)
        monkeypatch.setattr(extraction, "_llm_instance_key", None)
        monkeypatch.setattr(extraction, "_prepare_llama_dll_paths", lambda: None)
        monkeypatch.setattr(config.llm, "model_path", str(model_path))
        monkeypatch.setattr(config.llm, "n_gpu_layers", 0)

        llm = extraction.load_model()
        assert init_count[0] == 1

        inference_error = []

        def run_inference():
            try:
                extraction._call_llm(llm, "prompt", "concurrent init test")
            except Exception as exc:
                inference_error.append(exc)

        t = threading.Thread(target=run_inference)
        t.start()

        # Wait until inference has actually started
        inference_started.wait(timeout=5)

        # The model is already initialized; re-requesting it should return
        # the same instance (from cache), not trigger a new Llama() init
        retrieved = extraction.load_model()
        assert init_count[0] == 1, (
            "load_model() must not reinitialize the model while inference is running"
        )
        assert retrieved is llm

        release_inference.set()
        t.join(timeout=5)
        assert not inference_error, f"Inference raised: {inference_error}"
