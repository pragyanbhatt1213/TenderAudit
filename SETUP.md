# TenderAudit Setup

## Minimal Offline Quick Review Setup (Recommended)

Quick review works offline without downloading an LLM or configuring an API key:

- Python 3.11+ for Quick Review and Node.js 20.19+ on the 20.x line or 22.12+
- Optional for scanned PDFs: [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) (`eng` language data; add `hin.traineddata` if you need Hindi OCR recognition — note that **Hindi UI/report rendering** works without `hin.traineddata`)

```powershell
# 1. One-time setup (.venv + requirements-quick.txt + frontend npm ci + alembic upgrade head)
powershell -ExecutionPolicy Bypass -File scripts/setup_demo.ps1

# 2. Normal startup (isolated rehearsal DB, or omit -Isolated for data/tenderaudit.db)
powershell -ExecutionPolicy Bypass -File scripts/start_demo.ps1 -Isolated
```

## Optional Full AI Setup

Use Python 3.12 or 3.13 for the full dependencies. On Windows run `powershell -ExecutionPolicy Bypass -File scripts/setup_demo.ps1 -FullAI`. The manual setup below uses uv. Weights and provider credentials are kept outside the source distribution.

PyMuPDF renders PDF pages. Poppler is only needed if the PyMuPDF renderer is unavailable and the `pdf2image` fallback is used.

## Backend

From the project root, create the environment and install Python dependencies:

```bash
uv venv
uv pip install -r requirements.txt
```

TenderAudit loads `.env` automatically. The default is `models/Qwen2.5-3B-Instruct-Q4_K_M.gguf`, with a 4096-token context, 512-token batch, full supported CUDA offload, and a 180-second generation timeout. Download the default model from the project root:

```bash
uv run hf download Qwen/Qwen2.5-3B-Instruct-GGUF qwen2.5-3b-instruct-q4_k_m.gguf --local-dir models
```

On case-sensitive systems set `LLM_MODEL_PATH=models/qwen2.5-3b-instruct-q4_k_m.gguf` in a local `.env` to match the downloaded filename. Retrieval embeddings and reranking run on CPU by default to leave GPU memory available for text generation; set `REQUIRE_GPU=1` when additional VRAM is available.

For GPU inference, install a `llama-cpp-python` build compatible with the local CUDA toolkit. The default package installation can run on CPU.

### Check multilingual retrieval

Run this in the backend environment to check the local MiniLM cache. The expected shape is `(2, 384)`.

```powershell
python -c "from sentence_transformers import SentenceTransformer as ST; print(ST('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', local_files_only=True, device='cpu').encode(['निविदा', 'tender']).shape)"
```

If weights are missing, use the same environment and user account to download the model files, then restart the backend. This command requires network access.

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', allow_patterns=['*.json','*.txt','*.model','model.safetensors'], force_download=True)"
```

If the report says keyword retrieval only, Qwen can still run with BM25. A Quick Review fallback means the local AI stage did not finish.

Start the API:

```bash
uv run uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

### Windows PowerShell and database migrations

The package API stores metadata in SQLite (`data/tenderaudit.db` by default, or `TENDERAUDIT_DB` if set) using Alembic migrations (`alembic/versions/`). On startup, `api.main:app` safely bootstraps an empty DB to `head`, backs up and upgrades older versioned DBs, and refuses unknown schemas without data loss.

```powershell
# Optional: use an isolated database path
$env:TENDERAUDIT_DB = "$PWD\data\tenderaudit.db"
$env:OCR_BACKEND = "tesseract"
$env:TESSERACT_CMD = "C:\Program Files\Tesseract-OCR\tesseract.exe"

# Run Alembic migrations explicitly (safe to repeat)
python -m alembic upgrade head

# Start the API (starts the single sequential package worker via FastAPI lifespan)
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

## OCR backends

Quick review defaults to Tesseract with `OCR_LANG=eng+hin`. Set `OCR_BACKEND=paddle` explicitly to try the optional PaddleOCR 3.x CPU backend for scanned PDFs and photos. Install `requirements-paddle.txt` in an isolated environment. The first use downloads the official mobile detection and recognition weights. Preload them before offline use. Hindi uses a single Devanagari recognizer with Latin letters and digits. English-only runs use the English recognizer. This backend supplies text and line boxes. It does not reconstruct table cells. Empty or failed predictions retry with Tesseract.

On Windows, install Tesseract and set its executable path when it is not on `PATH`:

```powershell
$env:TESSERACT_CMD = 'C:\Program Files\Tesseract-OCR\tesseract.exe'
```

On Debian-based Linux distributions:

```bash
sudo apt-get install tesseract-ocr
```

To select Tesseract directly, set `OCR_BACKEND=tesseract`. The optional `OCR_BACKEND=unlimited_ocr` backend uses `baidu/Unlimited-OCR-2` and requires a compatible CUDA GPU.

## Frontend

Install dependencies and run the Vite development server:

```bash
cd frontend
npm ci
npm run dev
```

The development server runs on port 5173 and proxies `/api` requests to `http://localhost:8000`.

## GitHub Pages

1. In your repository, open **Settings → Pages** and select **GitHub Actions** under **Build and deployment → Source**. The repository must have Pages and Actions enabled.
2. Include [.github/workflows/ci.yml](.github/workflows/ci.yml) when publishing the project. A push to the default branch builds both frontends, runs the checks and publishes the static demo only after both jobs succeed.
3. If you enabled Pages after the push, open **Actions → TenderAudit CI → Run workflow** and select the default branch. Open the deployment URL under **Publish interactive demo**. For a fork, update the two README demo links to your own Pages address.

To preview without a backend, run the following in the repository root after installing frontend dependencies.

```bash
npm --prefix frontend run build:pages
npm --prefix frontend run preview:pages
```

Open the URL printed by Vite. The Pages build uses a separate React entry point with relative asset paths, so it also works below a project subdirectory. Only `frontend/dist/pages/` is uploaded. Files in `frontend/public/` are public, including the sample PDFs and preview images. Keep private documents elsewhere.

The workflow sets the source link from the current repository. To include a video, set **Settings → Secrets and variables → Actions → Variables → New repository variable** named `DEMO_VIDEO_URL` to a public HTTPS link and run the workflow again. Without a link the video button stays hidden. Never use frontend variables for secrets.

Normal `npm run dev` and `npm run build` still use the full application. Building the full app cleans `dist/`, so run `build:pages` last when previewing both versions.

## Tests and evaluation

See the [eligibility benchmark](eval/README.md) for results and input requirements. Install `requirements-ci.txt` for the backend test suite. The Linux workflow installs CPU PyTorch first. See [the workflow](.github/workflows/ci.yml) for the exact steps. The minimal installation supports the Quick Review check in the [README](README.md).

From the project root, run:

```bash
uv run python -m pytest -q
```

To evaluate predictions against annotated examples, use:

```bash
uv run python -m tests.eval --dataset dataset/golden
```

The dataset should contain JSON records with `ground_truth` and `prediction` keys, optionally with `source_chunks`. The evaluator writes `eval_report.json` in the current directory unless `--report` specifies another location.

For the local-model benchmark, place labeled tender PDFs in `eval/pdfs/` and update `eval/sample_ground_truth.json`. Check the annotation schema and Markdown table before running models:

```bash
python eval/run_benchmark.py --dry-run
python eval/run_benchmark.py
```

The benchmark writes `eval/results.json` and `eval/results.md`. To include the optional Gemini baseline, install `google-genai`, set `GEMINI_API_KEY`, and run `python eval/run_benchmark.py --include-gemini`; this sends the selected PDFs to Gemini.

## Configuration

| Variable | Description |
|---|---|
| `LLM_MODEL_PATH` | Local GGUF model path |
| `OCR_BACKEND` | `tesseract` (default), `paddle`, or `unlimited_ocr` |
| `TESSERACT_CMD` | Tesseract executable path |
| `MULTIMODAL_ENABLED` | Set to `1` to enable optional table recovery with Qwen2-VL |
| `MULTIMODAL_MODEL_NAME` | Hugging Face model ID for multimodal table recovery |
| `MULTIMODAL_MODEL_PATH` | Optional local path to the multimodal model |
| `MULTIMODAL_LOCAL_ONLY` | Avoid downloading the multimodal model at runtime |
