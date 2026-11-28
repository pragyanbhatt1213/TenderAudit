# TenderAudit Setup

## Requirements

- Python 3.12 or later and `uv`
- Node.js 20.19 or later and npm for the web interface
- A local GGUF instruction model for language-model extraction
- An OCR backend for scanned pages; Tesseract is the CPU fallback

PyMuPDF renders PDF pages. Poppler is only needed if the PyMuPDF renderer is unavailable and the `pdf2image` fallback is used.

## Backend

From the project root, create the environment and install Python dependencies:

```bash
uv venv
uv pip install -r requirements.txt
```

TenderAudit loads `.env` automatically. The default is `models/Qwen2.5-3B-Instruct-Q4_K_M.gguf`, with a 4096-token context, 512-token batch, full supported CUDA offload, and a 90-second generation timeout. Download the default model from the project root:

```bash
uv run hf download Qwen/Qwen2.5-3B-Instruct-GGUF qwen2.5-3b-instruct-q4_k_m.gguf --local-dir models
```

Set `LLM_MODEL_PATH` to use another local GGUF model. Retrieval embeddings and reranking run on CPU by default to leave GPU memory available for text generation; set `REQUIRE_GPU=1` when additional VRAM is available.

For GPU inference, install a `llama-cpp-python` build compatible with the local CUDA toolkit. The default package installation can run on CPU.

Start the API:

```bash
uv run uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

## OCR backends

`OCR_BACKEND=paddle` selects PP-StructureV3, the default layout and OCR backend. Install PaddleOCR and a compatible PaddlePaddle build for the current platform to enable it. If PaddleOCR is unavailable, the router can use Tesseract.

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

## Tests and evaluation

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
| `OCR_BACKEND` | `paddle` (default), `tesseract`, or `unlimited_ocr` |
| `TESSERACT_CMD` | Tesseract executable path |
| `MULTIMODAL_ENABLED` | Set to `1` to enable optional table recovery with Qwen2-VL |
| `MULTIMODAL_MODEL_NAME` | Hugging Face model ID for multimodal table recovery |
| `MULTIMODAL_MODEL_PATH` | Optional local path to the multimodal model |
| `MULTIMODAL_LOCAL_ONLY` | Avoid downloading the multimodal model at runtime |
