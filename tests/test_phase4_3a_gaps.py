"""Milestone 4.3A regression tests reproducing the verified Phase 4.2 audit gaps."""
from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import fitz
import openpyxl
import pytest
from fastapi.testclient import TestClient

import api.main as main_mod
import api.tenders as tenders_mod
import storage.database as db_mod
from ingestion.spreadsheet import read_xlsx


def _setup_env(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "data" / "tenderaudit.db"
    uploads = tmp_path / "uploads"
    outputs = tmp_path / "outputs"
    uploads.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TENDERAUDIT_DB", str(db_path))
    monkeypatch.setenv("TENDERAUDIT_POLL_SECONDS", "0.05")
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


def _make_formatted_xlsx_bytes() -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "BOQ"
    ws.append(["Item Description", "Qty", "Unit", "Rate", "Total"])
    ws.append(["Sedan Car", 1, "Nos", 750000.5, 750000.5])
    ws["D2"].number_format = "#,##0.00"
    ws["E2"].number_format = "#,##0.00"
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


class TestPhase4_3AGaps:

    def test_1_and_2_full_mode_shared_assembly_and_conflict_blocks_decision(self, tmp_path, monkeypatch):
        _setup_env(tmp_path, monkeypatch)
        p_no = _make_pdf_bytes(["Bid Number : GEM/2026/B/1000001", "EMD Details : Required : No"])
        p_amt = _make_pdf_bytes(["EMD Amount in INR : 32,000"])

        class _FakePipeline:
            def __init__(self, job_id, persist_dir=":memory:"):
                self.job_id = job_id

            def run(self, file_path, output_path=None, progress_callback=None):
                import fitz
                txt = "\n".join(p.get_text() for p in fitz.open(file_path))
                # First doc has tender_id + emd_required=False + checklist; second has emd_amount=32000
                if "Required : No" in txt:
                    return {
                        "metadata": {"tender_id": "GEM/2026/B/1000001"},
                        "emd_and_exemptions": {"emd_required": False, "emd_amount": None},
                        "eligibility_criteria": {"min_avg_annual_turnover": 2000000},
                        "evidence": [
                            {"field": "tender_id", "value": "GEM/2026/B/1000001", "source": {"page": 1, "exact_text": "GEM/2026/B/1000001"}},
                            {"field": "emd_required", "value": False, "source": {"page": 1, "exact_text": "EMD Details : Required : No"}},
                            {"field": "document", "value": "PAN Card", "source": {"page": 1, "exact_text": "PAN Card"}},
                        ],
                        "technical_specifications": [],
                        "scope_of_work": {"summary": "Supply vehicle"},
                        "boq_items": [],
                        "delivery_locations": [],
                        "compliance_red_flags": [],
                    }
                return {
                    "emd_and_exemptions": {"emd_required": True, "emd_amount": 32000},
                    "evidence": [
                        {"field": "emd_amount", "value": 32000, "source": {"page": 1, "exact_text": "EMD Amount in INR : 32,000"}},
                    ],
                    "technical_specifications": [],
                    "scope_of_work": {},
                    "boq_items": [],
                    "delivery_locations": [],
                    "compliance_red_flags": [],
                }

        import tender_extraction.main as te_main
        monkeypatch.setattr(te_main, "TenderExtractionPipeline", _FakePipeline)

        with TestClient(main_mod.app) as client:
            pkg_id = client.post("/tenders", json={"title": "Full Conflict"}).json()["id"]
            # Use distinct content so both are accepted
            r1 = client.post(f"/tenders/{pkg_id}/documents", files={"file": ("no_emd.pdf", p_no, "application/pdf")})
            r2 = client.post(f"/tenders/{pkg_id}/documents", files={"file": ("amt_emd.pdf", p_amt, "application/pdf")})
            assert r1.status_code == 202 and r2.status_code == 202

            # Force deterministic order by patching _FakePipeline? Actually both docs run; one has emd_required=False, one has emd_amount=32000
            run_id = client.post(f"/tenders/{pkg_id}/runs", json={"mode": "full"}).json()["run_id"]
            assert _poll(client, pkg_id, run_id)["status"] == "done"

            rep = client.get(f"/tenders/{pkg_id}/runs/{run_id}/report").json()
            assert rep["coverage"]["decision_allowed"] is False
            assert rep["review_status"] in ("blocked", "review_required")
            assert len(rep["blocking_reasons"]) >= 1
            assert rep["metadata"] is not None
            assert rep["metadata"]["tender_id"] == "GEM/2026/B/1000001"
            assert len(rep["checklist"]) >= 1

    def test_3_xlsx_numeric_number_format_preserves_trailing_zero(self, tmp_path, monkeypatch):
        xlsx_bytes = _make_formatted_xlsx_bytes()
        blocks = read_xlsx(xlsx_bytes, document_id="doc1")
        rate_blk = next(b for b in blocks if b["locator"]["range"] == "D2")
        assert rate_blk["raw_text"] == "750000.50"

    def test_5_and_6_default_mode_and_archive_outcomes_persisted(self, tmp_path, monkeypatch):
        _setup_env(tmp_path, monkeypatch)
        p1 = _make_pdf_bytes(["Bid Number : GEM/2026/B/2000002"])
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as zf:
            zf.writestr("bid.pdf", p1)
            zf.writestr("skipped.xyz", b"unsupported")

        with TestClient(main_mod.app) as client:
            pkg = client.post("/tenders", json={"title": "Mode & Archive", "default_mode": "full"}).json()
            pkg_id = pkg["id"]
            assert pkg["default_mode"] == "full"

            r_zip = client.post(
                f"/tenders/{pkg_id}/documents",
                files={"file": ("bundle.zip", zbuf.getvalue(), "application/zip")},
            )
            assert r_zip.status_code == 202

            # Re-fetch package/manifest after refresh: unsupported member must still be visible
            pkg_after = client.get(f"/tenders/{pkg_id}").json()
            assert pkg_after["default_mode"] == "full"
            assert len(pkg_after.get("archive_outcomes", [])) >= 1
            assert any(o["display_name"] == "skipped.xyz" and o["status"] == "unsupported" for o in pkg_after["archive_outcomes"])
