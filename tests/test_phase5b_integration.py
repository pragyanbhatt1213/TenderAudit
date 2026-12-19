"""Phase 5B regression tests: explicit document role persistence & BOQ banner header scanning."""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import fitz
import openpyxl
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import api.main as main_mod
import api.tenders as tenders_mod
import storage.database as db_mod
from ingestion.package_adapter import extract_document_package_data


def _setup_env(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "phase5b_test.db"
    up_dir = tmp_path / "uploads"
    out_dir = tmp_path / "outputs"
    up_dir.mkdir(exist_ok=True)
    out_dir.mkdir(exist_ok=True)
    monkeypatch.setenv("TENDERAUDIT_DB", str(db_path))
    monkeypatch.setenv("TENDERAUDIT_POLL_SECONDS", "0.05")
    monkeypatch.setattr(tenders_mod, "UPLOAD_DIR", up_dir)
    monkeypatch.setattr(tenders_mod, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(tenders_mod, "POLL_INTERVAL_SECONDS", 0.05)
    db_mod.reset_engine()


def _pdf_bytes(line: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), line)
    return doc.tobytes()


def test_explicit_role_persists_while_zip_and_unknown_stay_auto(tmp_path, monkeypatch):
    _setup_env(tmp_path, monkeypatch)
    p1 = _pdf_bytes("Bid Number : GEM/2026/B/8357933")
    p2 = _pdf_bytes("General terms and conditions for vehicle hiring")

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr("annexure_terms.pdf", _pdf_bytes("Registered office in Dehradun"))

    with TestClient(main_mod.app) as client:
        pkg_id = client.post("/tenders", json={"title": "Role Persistence"}).json()["id"]

        # Explicit user role
        r_user = client.post(
            f"/tenders/{pkg_id}/documents",
            files={"file": ("doc_custom.pdf", p1, "application/pdf")},
            data={"role": "terms"},
        )
        assert r_user.status_code == 202
        assert r_user.json()["role"] == "terms"
        assert r_user.json()["role_source"] == "user"

        # Invalid role -> 422
        r_bad = client.post(
            f"/tenders/{pkg_id}/documents",
            files={"file": ("bad.pdf", p2, "application/pdf")},
            data={"role": "nonexistent_role"},
        )
        assert r_bad.status_code == 422

        # 'unknown' falls back to auto classification
        r_auto = client.post(
            f"/tenders/{pkg_id}/documents",
            files={"file": ("auto_doc.pdf", p2, "application/pdf")},
            data={"role": "unknown"},
        )
        assert r_auto.status_code == 202
        assert r_auto.json()["role_source"] == "auto"

        # ZIP upload ignores any top-level role and classifies each member independently
        r_zip = client.post(
            f"/tenders/{pkg_id}/documents",
            files={"file": ("bundle.zip", zip_buf.getvalue(), "application/zip")},
            data={"role": "financial_boq"},
        )
        assert r_zip.status_code == 202
        assert r_zip.json()["members"][0]["role_source"] == "auto"

    # Simulate backend restart and verify persisted manifest
    db_mod.reset_engine()
    with TestClient(main_mod.app) as client2:
        manifest = client2.get(f"/tenders/{pkg_id}/documents").json()
        by_name = {d["display_name"]: d for d in manifest}
        assert by_name["doc_custom.pdf"]["role"] == "terms"
        assert by_name["doc_custom.pdf"]["role_source"] == "user"
        assert by_name["auto_doc.pdf"]["role_source"] == "auto"
        assert by_name["annexure_terms.pdf"]["role_source"] == "auto"


def test_boq_header_detected_below_banner_rows_and_preserves_decimals(tmp_path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "BOQ"
    ws["A1"] = "SYNTHETIC BANNER ROW"
    ws["A2"] = "Reference Bid: GEM/2026/B/8357933"
    ws.append([])
    ws.append(["Item Description", "Quantity", "Unit", "Estimated Rate", "Total Amount"])
    ws.append(["SUV Allocation", 1, "Lot", 750000.5, 750000.5])
    ws["D5"].number_format = "#,##0.00"
    ws["E5"].number_format = "#,##0.00"
    ws.append(["Monthly Charges", 24, "Months", 62500.0, "=B6*D6"])
    xlsx_path = tmp_path / "banner_boq.xlsx"
    wb.save(str(xlsx_path))

    res = extract_document_package_data(xlsx_path, document_id="d_boq", display_name="banner_boq.xlsx")
    items = res["boq_items"]
    assert len(items) == 2
    assert items[0]["estimated_rate_exact"] == "750000.50"
    assert items[0]["total_exact"] == "750000.50"
    assert items[1]["total_cache_unavailable"] is True
    assert items[1]["total_exact"] is None


def test_gem_metadata_extraction_across_layouts_and_masked_values(tmp_path):
    from tender_extraction.evidence import reconcile_pdf
    from tender_extraction.schemas import ExtractionResult

    # Layout 1: Two-line GeM labels + masked Office Name + Beneficiary on later page
    doc1 = fitz.open()
    p1 = doc1.new_page()
    p1.insert_text((50, 72), "Ministry/State Name\nMinistry Of Defence\nDepartment Name\nDepartment Of Defence\nOrganisation Name\nDg Of Defence Estate\nOffice Name\n***********\nItem Category\nMonthly Basis Cab & Taxi Hiring Services - SUV\nContract Period\n2 Year(s)")
    p2 = doc1.new_page()
    p2.insert_text((50, 72), "Beneficiary : CEO\nCantonment Board Dehradun, Department of Defence")
    pdf1 = tmp_path / "gem_layout.pdf"
    doc1.save(str(pdf1))

    pages1 = [{"page": i + 1, "text": p.get_text(), "is_ocr": False} for i, p in enumerate(fitz.open(str(pdf1)))]
    res1 = reconcile_pdf(ExtractionResult(), pages1, str(pdf1))
    assert res1.metadata.ministry == "Ministry Of Defence"
    assert res1.metadata.department == "Department Of Defence"
    assert res1.metadata.organization == "Dg Of Defence Estate"
    assert res1.metadata.buyer == "Cantonment Board Dehradun"
    assert "Monthly Basis Cab & Taxi Hiring Services - SUV" in (res1.metadata.tender_description or "")

    # Layout 2: Inline single-line labels
    doc2 = fitz.open()
    p2_1 = doc2.new_page()
    p2_1.insert_text((50, 72), "Buyer Name: Directorate of Supplies\nBid Description: Supply of Desktop Workstations\nOffice Name: N/A")
    pdf2 = tmp_path / "inline_layout.pdf"
    doc2.save(str(pdf2))

    pages2 = [{"page": 1, "text": fitz.open(str(pdf2))[0].get_text(), "is_ocr": False}]
    res2 = reconcile_pdf(ExtractionResult(), pages2, str(pdf2))
    assert res2.metadata.buyer == "Directorate of Supplies"
    assert res2.metadata.tender_description == "Supply of Desktop Workstations"


def test_numbered_metadata_rejected_and_closing_date_extracted(tmp_path):
    from tender_extraction.evidence import reconcile_pdf
    from tender_extraction.schemas import ExtractionResult

    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text((50, 72), "Office Name:\n2. Account\nBid Submission Closing Date: 28-12-2026 15:00")
    pdf = tmp_path / "nit_misc.pdf"
    doc.save(str(pdf))

    pages = [{"page": 1, "text": fitz.open(str(pdf))[0].get_text(), "is_ocr": False}]
    res = reconcile_pdf(ExtractionResult(), pages, str(pdf))
    assert res.metadata.buyer is None
    assert res.metadata.submission_deadline == "28-12-2026 15:00"


