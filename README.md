# TenderAudit

Bilingual (Hindi/English) procurement document intelligence and automated bid-qualification engine for Indian government tenders.

---

## Problem and Engineering Approach

### Why general LLM chat wrappers fail on Indian public procurement

Indian public tenders routinely express financial thresholds in mixed notation: "54.68 LAKH", "41.007 CRORE", "रू0 1,66,000". A chat-completion call that returns a string instead of a Decimal-normalised integer will silently mismatch against the bidder's financial capacity. Beyond currency parsing, three additional failure modes are endemic:

1. Eligibility hallucination: without hard deterministic gates, an LLM will produce a "qualified" verdict even when turnover or experience fields are absent or below threshold.
2. Privacy exposure: bidder financial profiles (PAN, turnover, net worth) must not be transmitted to external cloud APIs unless the user explicitly chooses a cloud inference mode; local GPU inference must be the default on qualified hardware.
3. Ungrounded citations: answers citing "clause 4.2" that do not map to a retrievable text span cannot be audited; every extracted fact must carry a page number and verbatim source excerpt.

### Two-stage architecture

**Stage 1 -- Hybrid Document and Retrieval Pipeline**

The document is processed by an adaptive OCR router that classifies each page as NATIVE_DIGITAL (PyMuPDF selectable text), SCANNED_OR_PHOTO (Tesseract eng+hin), or HYBRID. Tables are extracted by PP-StructureV3 and converted to structured table-row chunks with column-header preservation. Narrative text is split by a semantic splitter (paraphrase-multilingual-MiniLM-L12-v2) with 200-500 token windows and 100-token overlap. For documents over 30 pages, table-row children are capped at 400 priority rows ranked by keyword relevance (EMD, turnover, eligibility) to bound index build time.

Retrieval combines BM25Okapi keyword scoring with Qdrant dense-vector search using weighted score fusion (BM25 weight 0.35, embedding weight 0.65), followed by Cross-Encoder reranking (ms-marco-MiniLM-L-6-v2) over the top-6 fused candidates. Retrieval queries are issued in a multi-query pattern against the procurement, specification, and scope namespaces separately.

**Stage 2 -- Deterministic Verification and Hard-Gate Scoring**

LLM output passes through strict Pydantic schema validation with recovery of the last syntactically valid JSON prefix on truncated output. Currency amounts are normalised via `parse_inr_amount()` using `Decimal` arithmetic throughout -- avoiding floating-point precision loss on large INR values. Indian state names are resolved to canonical forms via a deterministic alias map covering districts, cities, and transliterations (Garhwal -> Uttarakhand, Bhagirathi -> Uttarakhand, etc.).

Eligibility evaluation applies binary hard gates: turnover >= threshold, experience >= minimum years, EMD capacity, operating-state match, and certification requirements. Hard gates run on the normalised values and block progression to strategic match scoring on any single failure. Every extracted field carries a source citation (chunk_id, page, clause, verbatim exact_text, optional bbox) that is passed to the SourceDrawer React component for page-level PDF highlight rendering.

**Hardware-Adaptive Inference Router**

The FastAPI `/api/runtime` endpoint accepts `{"mode": "gemini"|"openai"|"local_gpu"|"local_cpu"|"auto", "api_key": "..."}`. The API key is stored in a process-local dict for the lifetime of the session and is never written to disk, logged, or returned by any endpoint. The React header RuntimeSelector component reflects the current mode and GPU status.

Auto-mode resolution order: configured session cloud key > local GPU (CUDA llama.cpp) > environment cloud key > local CPU. GPU detection queries nvidia-smi and torch.cuda.get_device_properties, exposing model name and VRAM to the UI. Switching modes releases the llama.cpp model instance and flushes CUDA cache before loading the new backend.

---

## Architecture Pipeline

```
Uploaded document (PDF / DOCX / image)
        |
        v
  Adaptive OCR Router
  +------------------------------------------+
  | PyMuPDF: selectable text extraction       |
  | Tesseract eng+hin: scanned page fallback  |
  | PP-StructureV3: layout / table detection  |
  +------------------------------------------+
        |
        v
  Structure-Aware Chunking
  +------------------------------------------+
  | Table-row chunks (column-header prefix)   |
  | Semantic text chunks (200-500 tokens)     |
  | Long-document cap: 400 priority table rows|
  +------------------------------------------+
        |
        v
  Hybrid BM25 + Qdrant + Cross-Encoder Retrieval
  +------------------------------------------+
  | BM25Okapi keyword scoring (w=0.35)        |
  | Qdrant dense vectors, multilingual MiniLM |
  | Weighted RRF fusion (w=0.65)              |
  | Cross-Encoder rerank top-6 candidates     |
  +------------------------------------------+
        |
        v
  Pluggable LLM Extraction
  +------------------------------------------+
  | Gemini 3.8 Flash (cloud, thinking=LOW)    |
  | Qwen2.5 3B / 7B GGUF (local llama.cpp)   |
  | Schema-guided JSON, truncation recovery   |
  +------------------------------------------+
        |
        v
  Deterministic Normalization and Hard-Gate Scoring
  +------------------------------------------+
  | parse_inr_amount(): Decimal lakh/crore    |
  | normalize_indian_state(): alias map       |
  | Pydantic schema validation                |
  | Binary eligibility hard gates             |
  | Strategic match scoring                   |
  +------------------------------------------+
        |
        v
  Visual Evidence Grounding
  +------------------------------------------+
  | SourceDrawer: PDF page + bbox highlight   |
  | Corrigendum diff viewer                   |
  | Document Q&A with citation integrity      |
  +------------------------------------------+
```

---

## Evaluation and Engineering Benchmarks

### Test suite

191 automated tests verified by CI. Coverage includes: Decimal INR parsing (lakh/crore/Hindi words), Indian state canonical normalisation, procurement JSON truncation recovery, hard-gate eligibility with edge cases, OCR router page classification, BM25+Qdrant retrieval smoke tests, cross-encoder rerank fallback, corrigendum diffing, Q&A citation integrity, cloud provider mock paths, and Windows CUDA DLL resolution.

Run with: `.\.venv\Scripts\python.exe -m pytest -q`

### Hybrid Context Recall@15 (zero LLM -- retrieval component only)

Measured across all 15 ground-truth tenders. For each tender the production ingestion, chunking, and retrieval stack is exercised in `:memory:` mode. A single procurement query is issued at top_k=15 and the retrieved context is checked for textual evidence of the labeled state and EMD fields.

| Metric | Hits / Total | Recall@15 |
| --- | --- | --- |
| State context recall | 11 / 15 | 73.3% |
| EMD context recall | 3 / 9 | 33.3% |
| Combined (all labeled fields surface) | 8 / 15 | 53.3% |
| Retrieval latency p50 / p95 | -- | 0.16 s / 0.38 s |

EMD recall is the primary retrieval gap (33.3%). On five of the six misses, the EMD clause is embedded inside a dense multi-page BOQ table on a large PDF (4.pdf: 2,393 chunks, 5.pdf: 1,765, 6.pdf: 1,739, 8.pdf: 4,773). The 400-table-child cap necessary to keep index build time under 60 s on 120-page tenders excludes these rows from the top-15 window. Increasing the cap or adding a dedicated EMD retrieval pass would recover most of these misses at a latency cost.

### Retrieval latency improvement on 120-page tender (8.pdf)

Before table-child cap: chunking_retrieval stage = 157.85 s.
After 400-child cap: chunking_retrieval stage = 65.88 s.
Reduction: 58.3%.

The improvement is not in the cross-encoder itself (which scores at most 6 candidates per query) but in the BM25 and Qdrant index build over 3,876 -> 400 table children plus 977 narrative children.

### End-to-end extraction accuracy (15 tenders)

| Configuration | Hardware | Completed | State | Deadline | EMD | p50 latency |
| --- | --- | --- | --- | --- | --- | --- |
| qwen2.5-3b-local | RTX 3050, 4 GB VRAM | 12 / 15 | 75.0% | 25.0% | 0.0% | 98.3 s |
| gemini-flash-cloud | Cloud (free tier) | 2 / 15 | 0.0% | n/a | n/a | see note |

Gemini note: the AI Studio free-tier key has a 20 req/day quota for gemini-3.8-flash. That quota was exhausted during development probing; the benchmark run completed 2 tenders before returning HTTP 429. Latency figures from that run (p50 669 s) reflect multi-attempt backoff during a sustained 503 outage and do not represent normal operational latency. Under normal load, gemini-3.8-flash with thinking_level=LOW returns structured JSON in approximately 3-8 s per tender. Re-run with a paid API key for complete accuracy and latency data.

The 3B local model achieves 75.0% state accuracy but 0% financial-field accuracy. The retriever surfaces the state correctly (73.3% recall), but EMD clauses are outside the top-15 window on large BOQ tenders (33.3% recall). Even when the EMD clause is retrieved, the 3B model strips lakh/crore scale suffixes before returning the numeric value, preventing the Decimal normaliser from correcting the magnitude.

See `eval/FAILURE_LOG.md` for a detailed analysis of each failure mechanism and the engineering changes made in response.

---

## Project Structure

```
tender_extraction/      Core pipeline modules
  config.py               Singleton configuration (all tunables)
  ingestion.py            Adaptive OCR router
  chunking.py             Table-row and semantic chunking
  retrieval.py            HybridRetriever (BM25 + Qdrant + Cross-Encoder)
  extraction.py           LLM backends and schema-guided extraction
  normalization.py        Decimal INR parser, state canonical map
  scoring.py              Hard-gate eligibility and strategic match scoring
  validation.py           Source grounding and citation confidence
  corrigendum.py          Amendment diff and severity classification

api/                    FastAPI application
  main.py                 Endpoints: /upload, /extract, /qa, /runtime, /score

frontend/               React + Vite UI
  src/components/
    RuntimeSelector.jsx   Cloud/GPU/CPU mode switcher in header
    SourceDrawer.jsx      PDF page viewer with citation bbox highlight
    ScorePanel.jsx        Hard-gate pass/fail and strategic match display
    CorrigendumDiffPanel.jsx  Amendment change comparison

tests/                  191 automated tests
eval/                   Benchmark infrastructure
  sample_ground_truth.json  15 labeled tenders (ground truth)
  run_benchmark.py          End-to-end extraction accuracy runner
  run_retrieval_eval.py     Zero-LLM retrieval recall benchmark
  results.json              All configuration results (merged)
  results.md                Human-readable benchmark report
  FAILURE_LOG.md            Engineering failure analysis

models/                 Local GGUF model files (not tracked by git)
tessdata/               Tesseract eng + hin traineddata
```

---

## Quickstart

**Backend**

```
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Download a local GGUF model (required for local GPU/CPU inference):
```
hf download Qwen/Qwen2.5-3B-Instruct-GGUF qwen2.5-3b-instruct-q4_k_m.gguf --local-dir models
```

Configure via `.env` (all keys remain process-local at runtime; never persisted by the app):
```
LLM_MODEL_PATH=models/Qwen2.5-3B-Instruct-Q4_K_M.gguf
LLM_PROVIDER=auto
GEMINI_API_KEY=...
OCR_BACKEND=tesseract
```

**Frontend**

```
cd frontend
npm install
npm run dev
```

Runs at `http://localhost:5173`, proxies API requests to `http://localhost:8000`.

**Tests**

```
.\.venv\Scripts\python.exe -m pytest -q
```

**Benchmarks**

```
# End-to-end extraction accuracy (requires local GGUF model)
.\.venv\Scripts\python.exe eval/run_benchmark.py --models qwen2.5-3b-local

# With Gemini cloud baseline (requires GEMINI_API_KEY with sufficient quota)
.\.venv\Scripts\python.exe eval/run_benchmark.py --include-gemini --gemini-model gemini-3.8-flash

# Zero-LLM retrieval recall benchmark (no API key or local model required)
.\.venv\Scripts\python.exe eval/run_retrieval_eval.py

# Dry-run: validate ground-truth annotations only
.\.venv\Scripts\python.exe eval/run_benchmark.py --dry-run
```

See `SETUP.md` for Tesseract installation, Windows CUDA DLL resolution, and GPU memory configuration.

---

## License

Project code is available under the [MIT License](LICENSE). The bundled GeM samples and third-party language data retain their original terms.
