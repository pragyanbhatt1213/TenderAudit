"""Phase 4.2B-4.2F integration tests: ZIP expansion, multi-format adapters, BOQ, previews, and Full AI."""
from __future__ import annotations

import io
import time
import zipfile
from decimal import Decimal
from pathlib import Path

import docx
import fitz
import openpyxl
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

import api.main as main_mod
import api.tenders as tenders_mod
import storage.database as db_mod
from ingestion.safe_zip import expand_zip


def _setup_env(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "data" / "tenderaudit.db"
    uploads = tmp_path / "uploads"
    outputs = tmp_path / "outputs"
    uploads.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TENDERAUDIT_DB", str(db_path))
    monkeypatch.setenv("TENDERAUDIT_POLL_SECONDS", "0.05")
    monkeypatch.setenv("OCR_BACKEND", "tesseract")
    db_mod.reset_engine()
    monkeypatch.setattr(tenders_mod, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(tenders_mod, "OUTPUT_DIR", outputs)
    monkeypatch.setattr(tenders_mod, "POLL_INTERVAL_SECONDS", 0.05)
    return db_path, uploads, outputs


def _poll(client: TestClient, pkg_id: str, run_id: str, timeout: float = 20.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/tenders/{pkg_id}/runs/{run_id}")
        assert r.status_code == 200
        d = r.json()
        if d["status"] in ("done", "failed", "cancelled"):
            return d
        time.sleep(0.05)
    pytest.fail(f"Run {run_id} timed out")


def _make_pdf_bytes(lines: list[str]) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    y = 72
    for line in lines:
        page.insert_text((72, y), line, fontsize=11)
        y += 20
    b = doc.tobytes()
    doc.close()
    return b


def _make_docx_bytes(paragraphs: list[str]) -> bytes:
    d = docx.Document()
    d.add_heading("Special Terms & Conditions", level=1)
    for p in paragraphs:
        d.add_paragraph(p)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def _make_xlsx_bytes() -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "BOQ"
    ws.append(["Item Description", "Qty", "Unit", "Rate", "Total", "Lot"])
    ws.append(["Sedan Staff Car", 2, "Nos", 750000, "=B2*D2", "Lot A"])
    ws.append(["Sub Total", None, None, None, 1500000, "Lot A"])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _make_png_bytes(text: str = "UK 07") -> bytes:
    img = Image.new("RGB", (400, 120), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), f"Local office in Dehradun. Vehicle {text} registration.", fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestSafeZipHardening:

    def test_rejects_symlink_and_windows_traversal_and_enforces_budget(self, tmp_path):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            # Windows backslash traversal
            zf.writestr("..\\evil.txt", b"bad")
            # Symlink entry
            zi = zipfile.ZipInfo("link.pdf")
            zi.external_attr = (0o120777 << 16)
            zf.writestr(zi, b"/etc/passwd")
            # Valid small CSV
            zf.writestr("ok.csv", b"id,name\n004512,Car\n")

        res = expand_zip(buf.getvalue(), output_dir=tmp_path / "out", max_total_bytes=1024)
        statuses = {m["original_name"]: m["status"] for m in res["members"]}
        assert statuses.get("..\\evil.txt", statuses.get("../evil.txt")) == "quarantined"
        assert statuses["link.pdf"] == "quarantined"
        assert statuses["ok.csv"] == "accepted"


class TestHeterogeneousPackageWorkflow:

    def test_zip_dedup_nested_multiformat_quick_review_and_previews(self, tmp_path, monkeypatch):
        _setup_env(tmp_path, monkeypatch)
        main_pdf = _make_pdf_bytes([
            "Notice Inviting Tender",
            "Bid Number : GEM/2026/B/7770001",
            "Minimum Average Annual Turnover of the bidder 20 Lakh",
            "Bid End Date/Time : 19-12-2026 17:00:00",
        ])
        foreign_pdf = _make_pdf_bytes([
            "Notice Inviting Tender",
            "Bid Number : GEM/2026/B/8889999",
            "Minimum Average Annual Turnover of the bidder 99 Lakh",
        ])
        terms_docx = _make_docx_bytes([
            "Years of Past Experience Required for same/similar service 3 Year",
            "Local office or branch in Dehradun.",
        ])
        boq_xlsx = _make_xlsx_bytes()
        csv_bytes = "BidID,Description,Qty\n004512,वाहन सेवा,2\n".encode("utf-8-sig")
        png_bytes = _make_png_bytes()

        # Nested zip containing PNG
        nested_buf = io.BytesIO()
        with zipfile.ZipFile(nested_buf, "w") as nz:
            nz.writestr("scan.png", png_bytes)

        # Outer zip containing duplicate of main_pdf, docx, xlsx, csv, unsupported .doc, and nested zip
        outer_buf = io.BytesIO()
        with zipfile.ZipFile(outer_buf, "w") as oz:
            oz.writestr("duplicate_main.pdf", main_pdf)
            oz.writestr("terms.docx", terms_docx)
            oz.writestr("boq.xlsx", boq_xlsx)
            oz.writestr("items.csv", csv_bytes)
            oz.writestr("legacy.doc", b"legacy binary doc")
            oz.writestr("nested.zip", nested_buf.getvalue())

        with TestClient(main_mod.app) as client:
            pkg_id = client.post("/tenders", json={"title": "Heterogeneous", "language": "en"}).json()["id"]

            # 1. Upload main PDF directly
            r_main = client.post(
                f"/tenders/{pkg_id}/documents",
                files={"file": ("main_bid.pdf", main_pdf, "application/pdf")},
            )
            assert r_main.status_code == 202
            assert r_main.json()["status"] == "accepted"

            # 2. Upload ZIP with duplicate + multi-format + nested ZIP + unsupported .doc
            r_zip = client.post(
                f"/tenders/{pkg_id}/documents",
                files={"file": ("bundle.zip", outer_buf.getvalue(), "application/zip")},
            )
            assert r_zip.status_code == 202
            zdata = r_zip.json()
            assert zdata["status"] == "expanded"
            assert zdata["totals"]["duplicate"] == 1
            assert zdata["totals"]["unsupported"] == 1
            assert zdata["totals"]["accepted"] == 4  # docx, xlsx, csv, nested png

            # 3. Upload foreign tender PDF — must be quarantined (included=False)
            r_foreign = client.post(
                f"/tenders/{pkg_id}/documents",
                files={"file": ("other_bid.pdf", foreign_pdf, "application/pdf")},
            )
            assert r_foreign.status_code == 202
            assert r_foreign.json()["status"] == "quarantined"
            assert r_foreign.json()["included"] is False

            # 4. Run Quick review
            run_id = client.post(f"/tenders/{pkg_id}/runs", json={"mode": "quick"}).json()["run_id"]
            term = _poll(client, pkg_id, run_id)
            assert term["status"] == "done", f"Run failed: {term}"

            rep = client.get(f"/tenders/{pkg_id}/runs/{run_id}/report").json()
            assert rep["metadata"]["tender_id"] == "GEM/2026/B/7770001"
            assert rep["eligibility_criteria"]["min_avg_annual_turnover"] == 2000000
            assert rep["eligibility_criteria"]["min_experience_years"] == 3
            # Foreign bid (99 Lakh) must NOT pollute findings; boq.xlsx (2) + items.csv (1) = 3 BOQ rows
            assert len(rep["boq_items"]) == 3
            xlsx_rows = [b for b in rep["boq_items"] if b["document_name"] == "boq.xlsx"]
            csv_rows = [b for b in rep["boq_items"] if b["document_name"] == "items.csv"]
            assert len(xlsx_rows) == 2 and len(csv_rows) == 1
            assert xlsx_rows[0]["total_cache_unavailable"] is True
            assert xlsx_rows[1]["is_summary_total"] is True

            # Verify previews for PDF, DOCX, XLSX, PNG
            manifest = client.get(f"/tenders/{pkg_id}/documents").json()
            by_name = {d["display_name"]: d["document_id"] for d in manifest}
            assert client.get(f"/tenders/{pkg_id}/runs/{run_id}/documents/{by_name['main_bid.pdf']}/preview?page=1").status_code == 200
            assert client.get(f"/tenders/{pkg_id}/runs/{run_id}/documents/{by_name['scan.png']}/preview").status_code == 200
            docx_prev = client.get(f"/tenders/{pkg_id}/runs/{run_id}/documents/{by_name['terms.docx']}/preview")
            assert docx_prev.status_code == 200 and docx_prev.json()["kind"] == "docx"
            xlsx_prev = client.get(f"/tenders/{pkg_id}/runs/{run_id}/documents/{by_name['boq.xlsx']}/preview")
            assert xlsx_prev.status_code == 200 and xlsx_prev.json()["kind"] == "spreadsheet"

    def test_non_pdf_package_workbook_and_docx_plus_image(self, tmp_path, monkeypatch):
        _setup_env(tmp_path, monkeypatch)
        terms_docx = _make_docx_bytes(["Local office or branch in Dehradun."])
        boq_xlsx = _make_xlsx_bytes()

        with TestClient(main_mod.app) as client:
            pkg_id = client.post("/tenders", json={"title": "Non-PDF"}).json()["id"]
            client.post(f"/tenders/{pkg_id}/documents", files={"file": ("terms.docx", terms_docx, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")})
            client.post(f"/tenders/{pkg_id}/documents", files={"file": ("boq.xlsx", boq_xlsx, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")})

            run_id = client.post(f"/tenders/{pkg_id}/runs", json={"mode": "quick"}).json()["run_id"]
            assert _poll(client, pkg_id, run_id)["status"] == "done"
            rep = client.get(f"/tenders/{pkg_id}/runs/{run_id}/report").json()
            assert rep["coverage"]["analyzed_count"] == 2
            assert len(rep["boq_items"]) == 2
            assert any(e["field"] == "local_office" for e in rep["evidence"])

    def test_full_ai_multi_document_orchestration_mocked(self, tmp_path, monkeypatch):
        _setup_env(tmp_path, monkeypatch)
        pdf1 = _make_pdf_bytes(["Bid Number : GEM/2026/B/5551111"])
        boq_xlsx = _make_xlsx_bytes()

        called_files = []

        class _FakePipeline:
            def __init__(self, job_id, persist_dir=":memory:"):
                self.job_id = job_id

            def run(self, file_path, output_path=None, progress_callback=None):
                called_files.append(Path(file_path).name)
                if progress_callback:
                    progress_callback(50, "Mock AI extracting")
                return {
                    "evidence": [{"field": "tender_id", "value": "GEM/2026/B/5551111", "source": {"page": 1, "exact_text": "GEM/2026/B/5551111"}}],
                    "technical_specifications": [{"component": "Sedan", "specs": {"fuel": "Petrol"}}],
                    "scope_of_work": {"summary": "Provide staff car"},
                    "boq_items": [],
                    "delivery_locations": [],
                    "compliance_red_flags": [],
                }

        import tender_extraction.main as te_main
        monkeypatch.setattr(te_main, "TenderExtractionPipeline", _FakePipeline)

        with TestClient(main_mod.app) as client:
            pkg_id = client.post("/tenders", json={"title": "Full Multi"}).json()["id"]
            client.post(f"/tenders/{pkg_id}/documents", files={"file": ("main.pdf", pdf1, "application/pdf")})
            client.post(f"/tenders/{pkg_id}/documents", files={"file": ("boq.xlsx", boq_xlsx, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")})

            run_id = client.post(f"/tenders/{pkg_id}/runs", json={"mode": "full"}).json()["run_id"]
            term = _poll(client, pkg_id, run_id)
            assert term["status"] == "done", f"Full multi-doc run failed: {term}"
            assert len(called_files) == 1  # PDF went to AI pipeline; XLSX went to deterministic adapter
            rep = client.get(f"/tenders/{pkg_id}/runs/{run_id}/report").json()
            assert rep["coverage"]["status"] == "complete"
            assert len(rep["technical_specifications"]) == 1
            assert len(rep["boq_items"]) == 2
