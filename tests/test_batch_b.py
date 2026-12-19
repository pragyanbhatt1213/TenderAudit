"""Regression checks using short synthetic clauses and bidder templates."""
import openpyxl

from ingestion.legacy_hindi import display_cell
from ingestion.package_adapter import extract_document_package_data
from tender_extraction.hindi import notice_fields, needs_schedule_retry, notice_pages, extraction_gaps


def test_notice_dates_and_money():
    text = ("आवेदन हेतु शुल्क Rs 500 + 18% GST= Rs. 590/- "
            "प्रतिवर्ष न्यूनतम टर्नओवर रैं २५,००,०००/- "
            "प्री-बिड बैठक ११ दिसंबर, २०२७ अपरान्ह 12.00 "
            "निविदा-दाताओं से दिनांक 21 दिसम्बर, 2027 अपरान्ह 03:30 बजे तक "
            "निविदा शुल्क 21 दिसम्बर, 2027 धरोहर की मूल प्रति सांय 17.00 बजे "
            "तकनीकी निविदा खोले जाने की तिथि 22 दिसम्बर, 2027 पूर्वान्ह 11.00 बजे")
    fields = {k: v for k, v, _ in notice_fields(text)}
    assert fields == dict(annual_turnover=2500000, tender_fee=590,
                          pre_bid_meeting="11-12-2027 12:00:00",
                          submission_deadline="21-12-2027 15:30:00",
                          physical_submission_deadline="21-12-2027 17:00:00",
                          bid_opening_date="22-12-2027 11:00:00")


def test_ambiguous_times_and_invalid_dates_are_omitted():
    assert not list(notice_fields("निविदा-दाताओं से दिनांक 31 फरवरी, 2027 को 15:00 बजे तक"))
    assert not list(notice_fields("निविदा-दाताओं से दिनांक 21 मार्च, 2027 ???? 03:00 बजे तक"))


def test_security_excludes_refund_and_penalty():
    text = ("धनराशि का 12 प्रतिशत की धनराशि ड्राफ्ट द्वारा कार्यपूर्ति प्रतिभूति "
            "आपूर्ति के पश्चात 6 प्रतिशत कार्यपूर्ति प्रतिभूति वापस करनी है। "
            "अनुमानित व्यय का 10 प्रतिशत दण्ड")
    assert [(k, v) for k, v, _ in notice_fields(text)] == [("performance_security_pct", 12)]


def test_mixed_notice_review():
    notice = "संशोधन पत्र (Corrigendum-3) निविदा अपलोड करने की अंतिम तिथि"
    pages = [notice, "विगत 03 वर्षो में अनुभव"]
    assert needs_schedule_retry(notice)
    assert not needs_schedule_retry(pages[1])
    assert notice_pages(pages) == [1]
    assert len(extraction_gaps(pages, [], [1])) == 2
    assert list(notice_fields(pages[1]))[0][:2] == ("experience_window_years", 3)


def test_font_guard():
    assert display_cell("ohfM;ksxzkQj", "Kruti Dev 010") == "वीडियोग्राफर"
    assert display_cell("izfr ux izzfr fnu", "Kruti Dev 010") == "प्रति नग प्रति दिन"
    assert display_cell("Camera", "Arial") == "Camera"


def test_template_distinguishes_blank_from_zero(tmp_path):
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append(["Item Description", "Item Code", "Qty", "Unit", "Rate entered by bidder", "Total"])
    sheet.append(["Equipment"])
    sheet.append(["Mªksu", "A", 1, "ea", None, 0])
    sheet["A3"].font = openpyxl.styles.Font(name="Kruti Dev 010")
    sheet.append(["Service", "B", 1, "ea", 0, 0])
    path = tmp_path / "bid.xlsx"
    book.save(path)
    blank, zero = extract_document_package_data(path, document_id="sheet", display_name=path.name)["boq_items"]
    assert blank["section"] == "Equipment"
    assert blank["item_name"] == "ड्रोन" and blank["source"]["exact_text"] == "Mªksu"
    assert blank["price_status"] == "unquoted" and blank["total_exact"] is None
    assert zero["price_status"] == "quoted" and zero["quoted_rate_exact"] == "0"
    assert zero["total_exact"] == "0"

