import pymupdf
import pytest

from ingestion.package_adapter import _schedule_deposits
from tender_extraction.eligibility import extract_structured_requirements
from tender_extraction.evidence import reconcile_pdf
from tender_extraction.schemas import ExtractionResult


def evidence(tmp_path, *texts):
    file = tmp_path/"terms.pdf"
    with pymupdf.open() as pdf:
        for _ in texts:
            pdf.new_page()
        pdf.save(file)
    pages = [dict(page=i, text=t, is_ocr=True) for i,t in enumerate(texts, 1)]
    return {e.field:e.value for e in reconcile_pdf(ExtractionResult(), pages, file).evidence}


def test_duration_and_split(tmp_path):
    assert evidence(tmp_path, "Contract Period 2 Years 4 Months 5 Days\nEMD Details\n1 / 7",
                    "Required No\nePBG Detail Required Yes") == {
                        "contract_period": "2 Years 4 Months 5 Days", "emd_required": False}


def test_different_section(tmp_path):
    assert "emd_required" not in evidence(tmp_path, "EMD Detail", "ePBG Detail Required No")


def test_schedule_separation():
    result = list(_schedule_deposits([dict(page=1,text="Schedule 2 EMD Amount (In INR) 10,000\nSchedule 4 EMD Amount 10000")]))
    assert [(r["lot"],r["value"]) for r in result] == [("Schedule 2",10000),("Schedule 4",10000)]


@pytest.mark.parametrize("group", ["MSE", "Startup"])
def test_partial(group):
    text = group + " Relaxation for Turnover\nYes | Partial | Turn over value - 12.5 (in lakhs)"
    x, = extract_structured_requirements([dict(page=1,text=text)],document_id="doc")["exemptions"]
    assert x["requirements"] == ["turnover"] and x["reduced_turnover_inr"] == "1250000"
    assert x["status"] == "conditional"


def test_fiscal_scope():
    text = "Over the current financial year and the last five financial years: One similar work ₹8 lakh"
    x, = extract_structured_requirements([dict(page=1,text=text)],document_id="doc")["eligibility_requirements"]
    assert x["includes_current_fy"] and x["lookback_years"] == 5
    assert "current financial year" in x["source"]["exact_text"]

