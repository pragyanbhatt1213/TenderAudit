"""
test_ocr_router.py — Unit tests for the Adaptive OCR Router, EXIF transposition,
table recovery, and pluggable OCR backends.

Fast CI tests using mock fixtures without requiring heavy weights or model downloads.
"""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

from tender_extraction.ingestion import (
    _ingest_pdf,
    _preprocess_image,
)
from tender_extraction.ocr_backends import (
    OCRPageResult,
    PaddleStructureBackend,
    TesseractBackend,
    UnlimitedOCR2Backend,
    get_ocr_backend,
    release_shared_ocr_backend,
)
from tender_extraction.table_extraction import _is_valid_text_table


def test_watermarked_scanned_page_routed_to_ocr():
    """A watermarked scanned PDF page must be routed to OCR."""
    mock_doc = MagicMock()
    mock_doc.__len__.return_value = 1

    header_text = "Tender Document | Page 1 of 12 | Bid Number: RFP/2026/123456789 | Date: 12-05-2026"
    mock_page = MagicMock()
    mock_page.rect.get_area.return_value = 500.0 * 700.0  # 350,000

    mock_page.get_image_info.return_value = [
        {"bbox": [20.0, 60.0, 480.0, 660.0]}
    ]

    mock_page.get_text.return_value = {
        "blocks": [
            {
                "type": 0,
                "lines": [
                    {
                        "spans": [
                            {"text": header_text, "size": 10, "flags": 0}
                        ]
                    }
                ],
            }
        ]
    }

    mock_doc.__getitem__.return_value = mock_page

    dummy_pdf_path = Path("fake_watermarked.pdf")

    mock_ocr_result = OCRPageResult(
        text="Recovered ATC scanned text clause 4.2",
        tables=[{"headers": ["Item", "Spec"], "rows": [["Sedan", "AC 2024"]]}],
        layout_blocks=[],
    )

    with patch("fitz.open", return_value=mock_doc), \
         patch("tender_extraction.ingestion._process_scanned_page", return_value=mock_ocr_result) as mock_ocr_call:

        pages = _ingest_pdf(dummy_pdf_path)

        assert len(pages) == 1
        page = pages[0]
        assert page["page_mode"] == "SCANNED_OR_PHOTO"
        assert page["is_ocr"] is True
        assert "Recovered ATC" in page["text"]
        assert len(page["ocr_tables"]) == 1
        assert page["ocr_tables"][0]["rows"][0][0] == "Sedan"
        assert mock_ocr_call.called


def test_exif_rotated_image_transposed():
    """EXIF-oriented photos are transposed before OCR."""
    img = Image.new("RGB", (200, 100), color="white")

    exif = img.getexif()
    exif[0x0112] = 6
    img._getexif = lambda: dict(exif)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    buf.seek(0)

    loaded_img = Image.open(buf)
    preprocessed = _preprocess_image(loaded_img)

    assert preprocessed.width == 100
    assert preprocessed.height == 200


def test_prose_table_filter_rejects_fake_tables():
    """The text strategy rejects prose incorrectly aligned as a table."""
    fake_prose_table = [
        [
            "The bidder must submit self attested copy of registration certificate along with PAN card",
            "and GST registration certificate of the firm or company as per instructions given in ATC",
        ],
        [
            "Failure to submit any of the requisite documents may lead to summary rejection of the bid",
            "at the technical evaluation stage without seeking any further clarification from the bidder",
        ],
    ]

    assert _is_valid_text_table(fake_prose_table) is False

    valid_technical_table = [
        ["Sl No", "Vehicle Category", "Monthly KM Limit", "Monthly Rate (INR)"],
        ["1", "Sedan AC (Commercial)", "2500 KM", "45000"],
        ["2", "SUV AC (Commercial)", "3000 KM", "60000"],
    ]

    assert _is_valid_text_table(valid_technical_table) is True


def test_ocr_backend_switching_and_release():
    """OCR backends can be switched and released."""
    release_shared_ocr_backend()

    tesseract_backend = get_ocr_backend("tesseract")
    assert isinstance(tesseract_backend, TesseractBackend)

    paddle_backend = get_ocr_backend("paddle")
    assert isinstance(paddle_backend, PaddleStructureBackend)

    unlimited_backend = get_ocr_backend("unlimited_ocr")
    assert isinstance(unlimited_backend, UnlimitedOCR2Backend)

    with patch.object(unlimited_backend, "release", wraps=unlimited_backend.release) as mock_release:
        release_shared_ocr_backend()
        assert mock_release.called

    release_shared_ocr_backend()
