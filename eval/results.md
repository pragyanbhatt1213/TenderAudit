# Tender Extraction Benchmark -- 15 Tenders

Ground-truth file: `eval/sample_ground_truth.json`.
PDF directory: `eval/pdfs/`.
Tenders: 15 labeled (Hindi, English, bilingual; digital and scanned).

---

## End-to-End Extraction Accuracy

Scoring rules: INR amounts normalized via `parse_inr_amount()` (Decimal lakh/crore),
deadlines by date+time normalization, experience as integer comparison, state via
whole-word canonical alias match. Accuracy counts non-null ground-truth fields only.

| Configuration | Status | Completed | EMD | Turnover | Experience | State | Deadline | Digital accuracy | Scanned accuracy | p50 (s) | p95 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen2.5-3b-local | partial | 12 / 15 | 0.0% | 0.0% | 0.0% | 75.0% | 25.0% | 21.2% | 20.0% | 98.30 | 128.01 |
| gemini-flash-cloud | partial | 2 / 15 | n/a | n/a | n/a | 0.0% | n/a | 0.0% | n/a | 669.58 | 936.02 |

Notes:
- qwen2.5-3b-local ran on NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM). Three tenders failed
  strict Pydantic procurement validation (missing `delivery_locations` or `source` fields).
- gemini-flash-cloud used an AI Studio free-tier key (20 req/day for gemini-3.8-flash). The daily
  quota was exhausted after 2 tenders; the remaining 13 returned HTTP 429 RESOURCE_EXHAUSTED.
  Latency figures (669-936 s) reflect multi-attempt backoff during a sustained 503 outage, not
  normal latency. Re-run with a paid API key for meaningful accuracy and latency data.

---

## Hybrid Retrieval Component — Recall@15 (15 tenders, zero LLM)

Query: `EMD earnest money deposit धरोहर राशि annual turnover टर्नओवर eligibility state location राज्य`
Top-k: 15  |  Completed: 15/15

| Metric | Hits / Total | Recall@15 |
| --- | --- | --- |
| State context recall | 11 / 15 | 73.3% |
| EMD context recall   | 3 / 9 | 33.3% |
| Combined recall      | 8 / 15 | 53.3% |

| Latency | p50 | p95 |
| --- | --- | --- |
| Retrieval only (query -> ranked chunks) | 0.14s | 0.40s |
| Ingest + index + retrieve (total)       | 9.27s | 60.12s |

Per-tender detail:

| Tender | Type | Chunks | State hit | EMD hit | Retrieve (s) |
| --- | --- | --- | --- | --- | --- |
| 1.pdf | digital | 50 | yes | n/a | 0.33 |
| 2.pdf | digital | 50 | yes | n/a | 0.11 |
| 3.pdf | digital | 335 | no | no | 0.09 |
| 4.pdf | digital | 2393 | yes | no | 0.13 |
| 5.pdf | digital | 1765 | yes | no | 0.14 |
| 6.pdf | digital | 1739 | yes | no | 0.13 |
| 7.pdf | scanned | 108 | no | yes | 0.38 |
| 8.pdf | digital | 4773 | no | no | 0.14 |
| 9.pdf | digital | 4868 | no | no | 0.18 |
| 10.pdf | digital | 24 | yes | n/a | 0.45 |
| 11.pdf | digital | 41 | yes | yes | 0.27 |
| 12.pdf | digital | 3 | yes | n/a | 0.13 |
| 13.pdf | digital | 9 | yes | yes | 0.34 |
| 15.pdf | digital | 2 | yes | n/a | 0.12 |
| 16.pdf | digital | 3 | yes | n/a | 0.24 |
