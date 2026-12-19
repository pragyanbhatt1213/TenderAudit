import sys
from types import SimpleNamespace

from PIL import Image

from eval.compare_ocr import present
from ingestion.package_adapter import extract_document_package_data
from tender_extraction import ingestion
from tender_extraction.ocr_backends import OCRPageResult, PaddleStructureBackend, TesseractBackend


def test_mobile_bilingual_recognizer(monkeypatch):
    calls = []

    def create(**options):
        calls.append(options)
        return SimpleNamespace(predict=lambda img: [{
            "rec_texts": ["निविदा EMD", "15:00"], "rec_scores": [.9, .8],
            "rec_boxes": [[1, 2, 3, 4], [2, 3, 5, 6]],
        }])

    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(__version__="3.8.0", PaddleOCR=create))
    monkeypatch.setattr(ingestion.config.ocr, "lang", "eng+hin")
    result = PaddleStructureBackend().extract_page(Image.new("L", (80, 60)))
    assert result.text == "निविदा EMD\n15:00"
    assert result.engine == "paddle"
    assert result.layout_blocks[0]["bbox"] == [1, 2, 3, 4]
    assert result.layout_blocks[1]["confidence"] == .8
    assert [o["text_recognition_model_name"] for o in calls] == ["devanagari_PP-OCRv5_mobile_rec"]


def test_fallback_is_page_local(monkeypatch):
    backend = PaddleStructureBackend()
    backend._v3 = True
    backend._engine = object()
    pages = iter([OCRPageResult(""), OCRPageResult("OK", engine="paddle")])
    monkeypatch.setattr(backend, "_predict_v3", lambda img: next(pages))
    monkeypatch.setattr(TesseractBackend, "__init__", lambda self: None)
    monkeypatch.setattr(TesseractBackend, "extract_page",
                        lambda self, img, page_num: OCRPageResult("retry", engine="tesseract"))
    image = Image.new("RGB", (50, 50))
    assert backend.extract_page(image).engine == "tesseract"
    assert backend.extract_page(image).engine == "paddle"


def test_photo_and_scanned_pdf_share_ocr(tmp_path, monkeypatch):
    image = Image.new("RGB", (90, 100), "white")
    photo = tmp_path / "upload.png"
    image.save(photo)
    calls = []

    def recognize(img, page_num):
        calls.append((img.mode, page_num))
        return OCRPageResult("DSC", engine="paddle")

    backend = SimpleNamespace(extract_page=recognize)
    monkeypatch.setattr(ingestion, "get_ocr_backend", lambda: backend)
    monkeypatch.setattr(ingestion, "_render_pdf_page_image", lambda *args, **kw: image)
    data = extract_document_package_data(photo, document_id="photo", display_name=photo.name)
    scan = ingestion._process_scanned_page(tmp_path / "scan.pdf", 2, backend)
    assert data["blocks"][0]["ocr_engine"] == scan.engine == "paddle"
    assert calls == [("L", 1), ("L", 2)]


def test_transcription_checks():
    assert present("२१ दिसम्बर, २०२६", "21 दिसम्बर, 2026")
    assert not present("GST 18%", "8%")
    assert not present("₹1,50,000", "1,00,000")

