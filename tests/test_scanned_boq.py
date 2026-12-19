"""Mixed scanned tenders and sheet templates with instructional banners."""
import fitz
import openpyxl

from ingestion.package_adapter import extract_document_package_data
from tender_extraction.evidence import reconcile_pdf
from tender_extraction.schemas import ExtractionResult


def test_numbered_guide_and_tax_columns_are_not_items_or_totals(tmp_path):
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.append(["Price schedule: enter a price for each item"])
    sheet.append(["NUMBER #", "TEXT #", "NUMBER #"])
    sheet.append(["Sl. No.", "Item Description", "Quantity", "Units", "Estimated Rate",
                  "GST Amount", "Total amount excluding taxes", "Total amount including taxes"])
    sheet.append([1, 2, 3, 4, 5, 3, 4, 5])
    sheet.append([1, "Ethernet cable", 3, "m", 15, 9, 45, 54])
    sheet.append(["Quoted Rate in Words"])
    path = tmp_path / "schedule.xlsx"
    workbook.save(path)
    data = extract_document_package_data(path, document_id="sheet", display_name=path.name)
    item, = data["boq_items"]
    assert item["item_name"] == "Ethernet cable"
    assert item["source"]["locator"]["range"] == "B5"
    assert item["quantity"] == 3
    assert item["estimated_rate_exact"] == "15"
    assert item["total_exact"] == "54"


def test_hindi_scan_separates_fee_deposit_and_deadline(tmp_path):
    path = tmp_path / "scan.pdf"
    with fitz.open() as doc:
        doc.new_page()
        doc.save(path)
    text = ("निविदा शुल्क Rs 800 + 18% GST "
            "धरोहर (EMD) के रूप में रू0 1,25,000.00 मात्र "
            "प्रतिवर्ष न्यूनतम टर्नओवर ₹ 30,00,000/- "
            "निविदा-दाताओं से दिनांक 14.03.2027 को सायं 04:30 बजे तक "
            "धरोहर की मूल प्रति दिनांक 14.03.2027 को सायं 05:00 बजे तक")
    report = reconcile_pdf(ExtractionResult(), [{"text": text, "page": 1, "is_ocr": True}], path)
    fields = {e.field: e.value for e in report.evidence}
    assert fields["annual_turnover"] == 3000000
    assert "min_avg_annual_turnover" not in fields
    assert fields["emd_amount"] == 125000
    assert fields["submission_deadline"] == "14-03-2027 16:30:00"
    assert all(e.ocr and e.source.page == 1 for e in report.evidence)

