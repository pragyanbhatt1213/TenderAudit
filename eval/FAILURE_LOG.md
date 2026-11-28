# Evaluation and reliability failures

This log records failure mechanisms observed in implementation or represented by regression tests. It does not claim that every fix has been validated against a production tender.

## CamScanner Devanagari OCR noise

- **Failure:** Scanned Hindi pages could produce empty or noisy text.
- **Cause:** The configured OCR language included Hindi, but the Paddle path selected English recognition; a Tesseract fallback also depended on locally installed language data.
- **Fix:** Hindi traineddata is prepared in the repository-local `tessdata/` directory, the local data path is configured for Tesseract, PaddleOCR can run its Devanagari recognizer, and empty Paddle output is retried with Tesseract.
- **Verification:** Unit tests cover local language-data preparation and the Paddle-to-Tesseract fallback. Runtime checks confirmed the configured Tesseract binary selects `eng+hin`. A representative CamScanner tender PDF is not present in this checkout, so its transcription accuracy remains unverified.

## Scoring JSON truncation at 512 tokens

- **Failure:** A short scoring generation limit could truncate JSON and prevent parsing.
- **Cause:** Scoring output was constrained to 512 tokens and parsing failures could interrupt evaluation.
- **Fix:** Scoring now requests 1024 tokens and falls back to the deterministic hard-gate pass rate when the model response cannot be parsed.
- **Verification:** `tests/test_gem_scoring.py::test_scoring_uses_hard_gate_fallback_when_llm_output_truncates`.

## Procurement JSON truncation at 1200 tokens

- **Failure:** The benchmark reported `finish_reason="length"` and incomplete procurement JSON on six scanned, Hindi, or multi-package tenders.
- **Cause:** The 1200-token completion ceiling could be exhausted before the structured procurement object closed. Grammar-constrained decoding enforces JSON syntax only while generation continues; it cannot force completion past the token limit.
- **Fix:** Procurement generation now allows 2048 completion tokens while bounding its prompt to the configured context window. The prompt requests concise descriptions and verbatim source excerpts of at most 120 characters. On a length-limited response, recovery keeps the last syntactically valid JSON prefix and closes open containers; Pydantic and required-field validation still run unchanged.
- **Verification:** `tests/test_extraction_recovery.py` verifies recovery and strict `ProcurementExtraction` validation. The full virtualenv suite passed (142 tests). A Qwen 3B run on `3.pdf`, `7.pdf`, `8.pdf`, and `11.pdf` completed without a logged truncation error, but accuracy was low (25% EMD, 0% for the other labeled fields), and extraction timeouts were observed in the initial run. The six originally reported PDFs were not all in this subset, so their outputs remain unverified.

## Long-document reranking latency

- **Failure:** On the 120-page `8.pdf`, the cross-encoder input window was 20 parent candidates per retrieval query; a proposed cap of 40 would not constrain those calls.
- **Fix:** Reranking now scores at most six fused candidates per query, retaining the highest hybrid-ranked candidates for reranking.
- **Verification:** In two subset runs, `8.pdf` `chunking_retrieval` measured 221.19s with the earlier 40-candidate ceiling and 159.29s with the six-candidate cap (28% lower, not the requested 70%). These stage timings include index building, table extraction, and query retrieval, and are not an isolated cross-encoder benchmark. A profiler also observed a 69.28s first reranker call while Hugging Face Hub metadata requests retried after DNS failure; subsequent calls were below 0.5s. Do not attribute all stage latency to cross-encoder scoring.

## Windows CUDA DLL resolution

- **Failure:** CUDA-enabled `llama-cpp-python` could fail to locate NVIDIA runtime DLLs on Windows.
- **Cause:** NVIDIA package `bin` folders are not always included in the process DLL search path.
- **Fix:** The extraction loader registers discovered NVIDIA and `llama_cpp` DLL directories before importing the runtime, and retries model initialization on CPU if GPU initialization fails.
- **Verification:** `tests/test_performance_tuning.py::test_model_initialization_retries_on_cpu_after_gpu_failure`. This test covers CPU fallback; it does not exercise every installed CUDA runtime layout.

## Few-shot scope example bias

- **Failure:** Scope extraction could return a sample site, schedule, or exclusion that was not in the uploaded tender.
- **Cause:** The production prompt included a concrete example naming “Building A” and excluding civil work.
- **Fix:** The scope example was removed. A regression test asserts that its sample facts are absent from the generated prompt.
- **Verification:** `tests/test_multilingual_ocr.py::test_scope_prompt_avoids_fixture_leak_and_handles_hindi`.

## Ground-truth provenance

- **Status:** The checkout does not contain `1794468751.pdf`. Its supplied EMD, turnover, experience, and state annotations are retained in `sample_ground_truth.json` as user-provided values and are marked as not locally verified. Deadline ground truth was not supplied. The remaining records are unlabeled templates and are excluded from metrics until annotated.

## Four-PDF Qwen 3B recheck: offline loading and serialized inference

- **Earlier failures:** A first cross-encoder load spent 69.28s retrying Hugging Face Hub metadata requests after DNS failure. Concurrent stages also used a single local llama.cpp inference lock, so timed-out calls could leave later extraction stages unable to start.
- **Fix:** Hugging Face model loaders now try the local cache first with offline defaults and retry online only after a recognized cache-miss exception. LLM calls wait for the inference lock within the 180-second configured call timeout, and the pipeline runs procurement extraction first, then specifications and scope sequentially.
- **Verification:** The full virtualenv suite passed (149 tests), with an additional focused test passing for procurement-first ordering. Both embedding and cross-encoder models loaded from cache during the four-PDF run; no online fallback, DNS retry, local-lock starvation, or inference-timeout error was logged.
- **Benchmark outcome:** The run completed with status `partial`: `7.pdf`, `8.pdf`, and `11.pdf` completed; `3.pdf` failed strict procurement validation because `compliance_red_flags` was missing. Successful-only p50/p95 end-to-end latency was 144.56s/264.98s. `8.pdf` took 278.36s end-to-end, including 156.10s in chunking/retrieval. Overall field accuracy was 0% for EMD, turnover, experience, and deadline, and 33.3% for state; digital field accuracy was 10.0% and scanned field accuracy 0%. These are measured results, not an accuracy improvement claim.

## Procurement retrieval and four-PDF recheck

- **Change under test:** Procurement extraction now receives dedicated hybrid retrieval results plus early-page chunks (pages 1–3), deduplicated against the retrieval results. `compliance_red_flags` may be omitted and defaults to an empty list. Benchmark scoring now recognizes equivalent deadline formats such as `2026-12-09T17:00` and `09.12.2026 upto 17:00 Hrs.`; the source prediction remains unchanged in `results.json`.
- **Verification:** `python -m pytest -q` passed 166 tests. `python eval/run_benchmark.py --models qwen2.5-3b-local --ids 3.pdf,7.pdf,8.pdf,11.pdf` completed all four PDFs. Retrieval produced 233, 26, 113, and 50 procurement chunks respectively. The scanned PDF logged that PaddleOCR was unavailable and fell back to Tesseract.
- **Measured results:** EMD 0/4, turnover 0/2, experience 0/2, state 1/4, and deadline 1/2. Digital field accuracy was 26.7%; scanned field accuracy was 0.0%. End-to-end p50/p95 were 106.58s/201.93s. `8.pdf` spent 157.85s in chunking/retrieval; the candidate cap did not eliminate this long-document stage cost.
- **Observed mismatches:** `3.pdf` predicted EMD 28,000 vs 31,200 and no required state; `7.pdf` predicted no labeled financial values or deadline and returned `Gadhwal` for the expected `Uttarakhand`; `8.pdf` returned building names rather than the expected state and no EMD; `11.pdf` predicted EMD 546,800 vs 5,468,000 and turnover 4,100,700 vs 410,070,000, with no experience value. Its deadline string matched the ISO ground truth after date/time normalization, and `Uttarakhand-UT` matched the expected state by whole-word comparison.
- **Conclusion:** The procurement retrieval change was exercised and the missing-list validation failure from the prior run did not recur, but the measured financial and scanned-document extraction accuracy remains poor. Do not describe this run as a general accuracy improvement.

## Decimal-scale, state normalization, and long-document index recheck

- **Amount parser:** `parse_inr_amount()` already uses `Decimal` multiplication for recognized lakh/crore suffixes. Added regression cases for `54.68 LAKH`, `41.007 CRORE`, `1.5 Crore`, and `2.25 Lakh`; all parse to 5,468,000, 410,070,000, 15,000,000, and 225,000 respectively. The live model output remains a separate failure: the 15-tender run returned numeric `546800` EMD and `410070` turnover for `11.pdf`, so the parser had no scale suffix to correct. Do not claim end-to-end amount accuracy is fixed.
- **State normalization:** Added deterministic state mapping for Indian state names and common districts/cities, including Garhwal/Gadhwal, Tehri, Bhagirathi, and the requested Uttar Pradesh and Rajasthan examples. Regression tests pass; the full run scored state 11/14 (78.6%), including `Gadhwal` and `Bhagirathi` location predictions matching Uttarakhand.
- **Long documents:** For documents over 30 pages, table/table-row child vectors are prioritized and capped at 400; narrative/OCR chunks remain indexed. On 120-page `8.pdf`, 3,876 table-row parent chunks were reduced to 400 table children, while 897 narrative/OCR chunks produced 977 indexed child spans (1,377 vectors total). The index/retrieval log still measured 39.2s, and the benchmark's combined chunking/retrieval stage measured 65.88s (previous 157.85s). This is a substantial reduction, but it does not meet the requested under-10-second target. `9.pdf` measured 36.1s for index/retrieval and 64.47s for the combined stage.
- **Four-PDF verification:** `3.pdf`, `7.pdf`, `8.pdf`, and `11.pdf` all completed. EMD, turnover, and experience accuracy were 0%; state was 75%; deadline was 50%. End-to-end p50/p95 were 185.45s/203.29s. `11.pdf` still did not yield correct EMD/turnover values.
- **Full benchmark:** `python eval/run_benchmark.py --models qwen2.5-3b-local` selected 15 labeled PDFs and found all 15, but completed 14; `15.pdf` failed strict validation because `compliance_red_flags[3].source` omitted `exact_text` and `bbox`. Final metrics and predictions are in `eval/results.json` and `eval/results.md`. No Gemini key was configured, so the cloud baseline was not run.

## Gemini 3.8 Flash migration: deprecation, thinking config, and inline PDF bytes

- **Failure:** Cloud extraction requests to `gemini-2.5-flash` returned `404 NOT_FOUND` ("no longer available to new users"), and full-document calls previously stalled until `ReadTimeout` at 181 s while the model spent the budget on reasoning tokens.
- **Cause:** Google retired `gemini-2.5-flash` for new users in favor of `gemini-3.8-flash`, and the default thinking behavior on 3.x models reserves tokens for extended reasoning before JSON emission.
- **Fix:** Default cloud model is now `gemini-3.8-flash` (`config.llm.gemini_model`), and every Gemini JSON extraction passes `types.GenerateContentConfig(response_mime_type="application/json", thinking_config=types.ThinkingConfig(thinking_level="LOW"))` — `thinking_level` replaces the deprecated `thinking_budget`, with a silent fallback to a plain JSON config when the installed SDK does not support `thinking_config`. PDFs are sent as inline `Part.from_bytes` payloads instead of the Files API, because uploaded files could stall in the `PROCESSING` state and hang `generate_content` indefinitely; all benchmark PDFs are below the 20 MB inline limit. Transient `503 UNAVAILABLE` responses are retried up to four times with backoff.
- **Verification:** 191 unit tests pass. The 15-tender cloud run completed only `1.pdf` and `2.pdf` before the API key's **free-tier daily quota (20 generate-content requests for `gemini-3.8-flash`) was exhausted** (`429 RESOURCE_EXHAUSTED`, reset window ~13 hours); the remaining 13 tenders are recorded as errors in `eval/results.json`. The two completed extractions answered the state field empty (0% state accuracy), and each call measured 373–966 s under the outage's high-demand 503 retries — the ~2–5 s target was not observable under this load. Re-run with a billed API key before quoting Gemini accuracy or latency numbers.

## Fresh 15-tender qwen2.5-3b-local run (RTX 3050, 4 GB)

- **Outcome:** 12 of 15 tenders completed. `10.pdf` and `12.pdf` failed strict procurement validation (`delivery_locations` omitted); `15.pdf` failed on `delivery_locations[0].source` missing `exact_text`/`bbox`.
- **Measured:** EMD 0/9, turnover 0/6, experience 0/3, state 9/12 (75.0%), deadline 1/4 (25.0%). End-to-end p50/p95: 98.30 s / 128.01 s. `8.pdf` (120 pages) chunking/retrieval measured 60.0 s with the 400-table-child cap, versus 157.85 s before that cap (−62%).
- **Conclusion:** Financial-amount extraction on the 3B model remains the weakest field (0% on EMD/turnover/experience); the deterministic `Decimal` lakh/crore parser is exercised in unit tests but the model emits unscaled numerics. These are measured results, not claims.
