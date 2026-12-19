# TenderAudit

**Review Indian government tenders in English or Hindi, with the source beside each finding.**

[Try the interactive demo](https://pragyanbhatt1213.github.io/TenderAudit/#sample) · [Run locally](#try-it-locally) · [See benchmark results](#evaluation) · [Setup guide](SETUP.md)

A tender might list the submission deadline in the main bid, put a local-office requirement in a scanned annexure, and change the deadline a week later in a corrigendum. TenderAudit brings those files into one review so you can see what applies, what changed, and which clauses still need a closer look.

![TenderAudit home screen](assets/homepage.png)

## Explore a real bid

The [browser demo](https://pragyanbhatt1213.github.io/TenderAudit/#sample) uses a GeM bid for monthly SUV hiring in Dehradun. It takes about a minute to explore.

1. Select **Average annual turnover** to see the ₹20 lakh threshold highlighted in the original bid.
2. Open **Bidder fit** and change the trial turnover from ₹15 lakh to ₹20 lakh. The comparison updates immediately.
3. Open **Checklist**, mark the documents you have ready, and select **Print brief**.

The demo uses a precomputed review. Trial values and checkmarks reset when you leave it. To upload your own documents, run the full application locally.

## What you can do locally

- **Review a package together.** Upload a main bid, annexures, price schedules and corrigenda as individual files or a ZIP. Supported formats include PDF, DOCX, XLS, XLSX, CSV, JPG and PNG.
- **Check eligibility conditions.** Inspect turnover, experience, similar-work alternatives and conditional exemptions alongside the supporting pages.
- **Follow amendments.** Compare original and revised terms. If two corrections disagree or a revision is missing, inspect the conflict before relying on the result.
- **Check the bill of quantities (BOQ).** Trace an item to its spreadsheet row. Blank prices stay unquoted, and formulas without cached results stay unavailable.
- **Share the review.** Switch report labels between English and Hindi without rerunning extraction or changing financial figures. Print a brief or export the findings as JSON.

## Try it locally

On Windows, start with **Python 3.13** and **Node.js 22.12 or newer**. Install [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) to read scanned documents. Run these commands in PowerShell from the project root.

```powershell
# First-time setup
powershell -ExecutionPolicy Bypass -File scripts/setup_demo.ps1

# Start the API and frontend
powershell -ExecutionPolicy Bypass -File scripts/start_demo.ps1
```

Open [localhost:5173](http://localhost:5173/), choose **Analyze tender**, and select **Quick Review**. For a first run, use the [main bid](frontend/public/demo/GeM-Bidding-10262878.pdf) and [scanned terms](frontend/public/demo/78.pdf) from `frontend/public/demo/`. Assign the roles **Main bid** and **Terms & ATC**.

On later visits, run only the startup command. Add `-Isolated` to use a separate rehearsal database. For manual installation, OCR configuration and optional model setup, see [SETUP.md](SETUP.md).

### Which mode should I use?

| Mode | Best for | Requirements |
|---|---|---|
| **Quick Review** | Structured bid fields, scanned terms, BOQs and amendments | Works offline after setup. No model or API key required. |
| **Full AI** | Additional help with less structured clauses, technical specifications and scope of work | [Configure a local GGUF model or a cloud provider](SETUP.md#optional-full-ai-setup). |

For confidential documents, choose Quick Review or a local model. Cloud inference can send document content to the selected provider.

## How it works

```mermaid
flowchart TD
    UI[React workspace] --> API[FastAPI]
    API --> DB[(SQLite)]
    DB --> Worker[Background worker]
    Worker --> Read[Read text, run OCR and parse spreadsheets]
    Read --> Rules[Extract structured requirements]
    Rules --> Resolve[Reconcile evidence and amendments]
    Rules -->|Full AI when needed| AI[Retrieve passages and generate candidates]
    AI --> Validate[Validate structure and citations]
    Validate --> Resolve
    Resolve --> Report[Report with source references and review notes]
    Report --> UI
```

**Document processing.** PyMuPDF reads native PDF text, Tesseract handles scans, and spreadsheet readers retain sheet and row references. The eligibility engine keeps related conditions together. For example, a clause allowing one high-value contract **or** two smaller contracts remains a choice between alternatives.

**Selective inference.** Full AI checks what the rules and tables have already recovered. When it needs more context, it combines BM25 keyword search with multilingual MiniLM embeddings in Qdrant. Matching short passages lead back to larger sections so the model can see nearby exceptions. The local benchmark used Qwen2.5-3B-Instruct Q4_K_M.

**Run history.** SQLAlchemy and Alembic manage the SQLite database. Each run records its input files and hashes. A background worker updates progress and renews its lease while processing. Uploaded files and report artifacts stay on disk, so a reviewer can return to a previous run after adding a corrigendum.

## Evaluation

On **10 GeM development PDFs**, both modes recovered **17 of 17 labeled complex conditions**, up from **12 of 17** under the same evaluator. The five additional matches were past-performance rules. Both modes also matched all 38 labeled relaxation flags.

| Measurement across the same 10 PDFs | Earlier run | Updated run |
|---|---:|---:|
| Complete eligibility conditions matched per mode | 12/17 | 17/17 |
| Quick Review total time | 22.20 s | 14.66 s |
| Full AI total time | 1,875.69 s | 543.75 s |
| Full AI model calls | 30 | 9 |

Selective inference reduced Full AI processing time by **71%** on an RTX 3050 Laptop GPU with 4 GB of memory. Quick Review matched the same labeled conditions without a model call, which is why it’s the default.

In a separate check on **two Hindi ZIP packages**, each mode recovered all **20 selected fields** with evidence and preserved **42 unquoted BOQ rows**.

**What the numbers mean.** These documents were used during development. The benchmark measures recovery of selected conditions, not accuracy on unseen tenders or the correctness of every generated section. Each Full AI timing includes one successful retry in place of a failed attempt. Two final reports still flagged specification and scope validation problems. A completed review does not certify bidder eligibility.

[Results by document and reproduction steps](eval/README.md) · [Machine-readable results](eval/results/d2_2_final.json) · [Reference conditions](eval/batch_c/reserve_conditions.json)

## Tests and deployment

The last local backend verification recorded **554 passing tests and two skips** for missing optional samples. [GitHub Actions](https://github.com/pragyanbhatt1213/TenderAudit/actions) runs the backend tests, frontend lint and both frontend builds on pushes and pull requests.

To run the checks on Windows after setup, use the following commands from the project root.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ci.txt
.\.venv\Scripts\python.exe -m pytest tests -q -rs
npm --prefix frontend run lint
npm --prefix frontend run build
npm --prefix frontend run build:pages
```

After checks pass on the default branch, the [workflow](.github/workflows/ci.yml) publishes only the static demo to GitHub Pages. The API, database, model weights and user uploads stay out of the deployment. See [Pages setup](SETUP.md#github-pages) to preview or deploy a fork.

## License

The project code is available under the [MIT License](LICENSE). The sample tender documents and third-party language data retain their original terms.
