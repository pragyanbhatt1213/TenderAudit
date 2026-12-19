from pathlib import Path

import fitz

from tender_extraction.evidence import reconcile_pdf
from tender_extraction.schemas import Chunk, ChunkMetadata, ExtractionResult


def _review(tmp_path, lines, **model):
    pdf = tmp_path / "notice.pdf"
    with fitz.open() as doc:
        for line in lines:
            doc.new_page().insert_text((30, 40), line)
        doc.save(pdf)
    return reconcile_pdf(ExtractionResult(**model), [{"page": i + 1} for i in range(len(lines))], pdf)


def test_geM_source_rows_replace_incorrect_model_values():
    path = Path("frontend/public/demo/GeM-Bidding-10262878.pdf")
    result = reconcile_pdf(
        ExtractionResult(emd_and_exemptions={"emd_amount": 1500000.0, "emd_required": True}),
        [{"page": n} for n in range(1, 4)], path,
    )
    assert result.eligibility_criteria.min_avg_annual_turnover == 2000000
    assert result.eligibility_criteria.min_experience_years == 3
    assert result.metadata.submission_deadline == "19-12-2026 17:00:00"
    assert result.metadata.bid_opening_date == "20-12-2026 17:00:00"
    assert result.emd_and_exemptions.emd_required is False
    assert result.emd_and_exemptions.emd_amount is None
    assert result.emd_and_exemptions.source.page == 2
    assert result.emd_and_exemptions.epbg_percentage == 5
    assert all(row.source.bbox and row.height > 0 for row in result.evidence)


def test_multiple_lots_require_review(tmp_path):
    result = _review(tmp_path, ["EMD Amount in INR 32,000", "EMD Amount in INR 42,000"],
                     emd_and_exemptions={"emd_amount": 32000.0})
    assert result.emd_and_exemptions.emd_amount is None
    assert result.emd_and_exemptions.emd_required is None
    assert result.review_notes and all(row.conflict for row in result.evidence)


def test_no_waiver_from_guarantee_or_percentage(tmp_path):
    result = _review(tmp_path, ["ePBG Percentage(%) 5.00", "EMD Amount 12%"])
    assert result.emd_and_exemptions.emd_required is None
    assert result.emd_and_exemptions.emd_amount is None
    assert result.emd_and_exemptions.source is None


def test_annual_is_not_average(tmp_path):
    result = _review(tmp_path, ["Annual turnover of the bidder should not be less than Rs.20 lakhs"])
    assert result.evidence[0].value == 2000000
    assert result.eligibility_criteria is None


def test_late_financial_clause_gets_context_with_original_citation():
    from tender_extraction.extraction import _procurement_context

    chunk = Chunk(chunk_id="late", metadata=ChunkMetadata(page=17),
                  text="preface " * 250 + "EMD Amount in INR 31,200")
    hits = _procurement_context([{"chunk": chunk, "score": 1}])
    excerpt = hits[0]["chunk"]
    assert hits[0]["score"] > 1 and "31,200" in excerpt.text
    assert len(excerpt.text) < 400 and len(chunk.text) > 2000
    assert excerpt.metadata.page == 17 and excerpt.chunk_id == "late"

