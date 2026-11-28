# TenderAudit

Bilingual (Hindi/English) procurement document intelligence and automated bid-qualification engine for Indian government tenders.

---

## Why TenderAudit

Standard LLM wrappers fail on Indian public tenders for four reasons:

* **Mixed Indian currency notation:** Clauses routinely mix formats (`"54.68 LAKH"`, `"41.007 CRORE"`, `"रू0 1,66,000"`). Passing raw strings or floats into eligibility checks causes silent magnitude errors.
* **Unreliable pass/fail verdicts:** LLMs often mark bids as qualified even when turnover, experience, or state-registration gates fail.
* **Bidder data privacy:** Uploading CA turnover certificates, PAN details, and fleet records to external APIs is unacceptable for many contractors; local GPU/CPU execution must work out of the box.
* **Ungrounded citations:** Every extracted clause requires a verifiable page number, verbatim excerpt, and bounding box rather than unbacked summaries.

TenderAudit solves this by **decoupling LLM extraction from deterministic compliance logic**--using an LLM strictly as a schema-bounded parser while Python handles currency normalization, hard-gate scoring, and citation grounding.

---

## Architecture

```
PDF / DOCX / Scan
       |
       v
[Adaptive OCR Router] ------> PyMuPDF (digital) | Tesseract eng+hin (scanned) | PP-StructureV3 (tables)
       |
       v
[Structure-Aware Chunking] -> Header-preserved table rows (capped at 400 priority rows for >30p docs) + semantic chunks
       |
       v
[Hybrid Retrieval] ---------> BM25 (0.35) + Qdrant Multilingual MiniLM (0.65) -> Cross-Encoder rerank (top-6)
       |
       v
[Pluggable LLM Runtime] ----> Auto | Cloud API (Gemini 3.8 Flash / OpenAI) | Local GPU (CUDA) | Local CPU (GGUF)
       |
       v
[Deterministic Rules] ------> Decimal INR parser -> State alias map -> Binary hard gates -> Page bbox grounding
```

### Key Engineering Decisions

* **Hybrid Retrieval & Table-Row Capping:** Combines `BM25Okapi` with Qdrant dense vectors (`paraphrase-multilingual-MiniLM-L12-v2`) and `ms-marco-MiniLM-L-6-v2` reranking across separate procurement, specification, and scope queries. Documents over 30 pages cap indexed table rows at 400 keyword-ranked rows to keep index builds fast.
* **Deterministic Verification (`normalization.py` & `scoring.py`):** Converts Indian scale suffixes using `Decimal` arithmetic, resolves district/project aliases (e.g., Garhwal, Bhagirathi -> Uttarakhand), recovers truncated JSON prefixes, and enforces binary eligibility hard gates before computing strategic match scores.
* **Hardware-Adaptive Runtime (`Auto | Cloud API | Local GPU | Local CPU`):** Exposes `/api/runtime` and a React header selector (`RuntimeSelector.jsx`) that detects CUDA VRAM (`nvidia-smi` / `torch.cuda`) and supports session-RAM-only cloud API keys (never written to disk or logs).
* **Visual Citation Grounding (`SourceDrawer.jsx`):** Maps every extracted claim back to its source PDF page and bounding box alongside a corrigendum diff viewer.

---

## Evaluation & Benchmarks

Evaluated across a 15-tender bilingual dataset (GeM, NHM, THDC, and state PWD tenders up to 120 pages) and **191 CI-verified automated tests**.

### Component & System Metrics

| Benchmark | Result | Notes |
| --- | --- | --- |
| Automated Test Suite | **191 passed** | Covers Decimal INR parsing, JSON recovery, hard gates, OCR routing, and runtime switching |
| 120-Page Retrieval Latency (`8.pdf`) | **157.85s -> 65.88s (-58.3%)** | Achieved via 400-row priority table capping and offline Hugging Face model loading |
| Hybrid Retrieval Latency (p50 / p95) | **0.16s / 0.38s** | Zero-LLM query latency across 15 tenders (`top_k=15`, in-memory Qdrant + BM25) |
| State Context Recall@15 | **73.3% (11 / 15)** | Misses occur only on unindexed letterhead headers or degraded CamScanner scans |
| EMD Context Recall@15 | **33.3% (3 / 9)** | Trade-off from the 400-row table cap excluding deep multi-page BOQ rows |

### End-to-End Extraction (15 Tenders)

| Configuration | Hardware | Completed | State | Deadline | EMD | p50 Latency |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen2.5-3b-local` (Q4_K_M) | RTX 3050 (4 GB VRAM) | 12 / 15 | 75.0% | 25.0% | 0.0% | 98.3s |
| `gemini-flash-cloud` (`gemini-3.8-flash`) | Cloud API (free tier) | 2 / 15 | 0.0% | n/a | n/a | see note |

* **Local 3B Trade-offs:** Quantized `Qwen2.5-3B` achieves 75.0% state accuracy on 4 GB VRAM, but strips `Lakh`/`Crore` suffixes into raw integers before returning JSON (dropping scale zeros) and misses BOQ EMD rows filtered by the 400-row cap.
* **Cloud Baseline Note:** The AI Studio free-tier key hit its 20 req/day quota after 2 tenders during probing; under normal load with `thinking_level="LOW"`, `gemini-3.8-flash` completes extraction in ~3-8s per tender. Detailed diagnostics are logged in `eval/FAILURE_LOG.md`.

---

## Project Structure

```
tender_extraction/   Core pipeline (ingestion, chunking, retrieval, extraction, normalization, scoring, validation)
api/                 FastAPI backend (/upload, /extract, /qa, /runtime, /score)
frontend/            React + Vite UI (RuntimeSelector, SourceDrawer, ScorePanel, CorrigendumDiffPanel)
eval/                15-tender ground truth, end-to-end & retrieval benchmarks, results.json, FAILURE_LOG.md
tests/               191 unit and integration tests
```

---

## Quickstart

### 1. Backend
```bash
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Optional local GGUF model for GPU/CPU inference:
```bash
hf download Qwen/Qwen2.5-3B-Instruct-GGUF qwen2.5-3b-instruct-q4_k_m.gguf --local-dir models
```

Environment variables (`.env` -- API keys can also be entered per session in the UI):
```env
LLM_MODEL_PATH=models/Qwen2.5-3B-Instruct-Q4_K_M.gguf
LLM_PROVIDER=auto
GEMINI_API_KEY=
OCR_BACKEND=tesseract
```

### 2. Frontend
```bash
cd frontend
npm install
npm run dev
```

### 3. Tests & Benchmarks
```bash
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe eval/run_retrieval_eval.py
.\.venv\Scripts\python.exe eval/run_benchmark.py --models qwen2.5-3b-local
```

See `SETUP.md` for Tesseract installation and Windows CUDA setup.

## License

MIT
