"""
ingestion.py — Multi-format document loading with Page-Level Adaptive OCR Router.

Features:
  1. PyMuPDF (fitz) primary layout inspection and 200 DPI rasterization (zero Poppler dependency).
  2. Page-Level Adaptive OCR Router:
     - NATIVE_DIGITAL: High selectable character density, low image coverage.
     - SCANNED_OR_PHOTO: Low selectable text or high image coverage (detects watermarked scans).
     - HYBRID: Mixed text + embedded scanned annexures merged in reading order.
  3. OpenCV preprocessing (EXIF transpose, deskewing, CLAHE, adaptive thresholding).
  4. Pluggable OCR backend integration (PaddleStructure, Unlimited-OCR-2, Tesseract).
"""

from __future__ import annotations

import concurrent.futures
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from tender_extraction.config import config
from tender_extraction.ocr_backends import (
    BaseOCRBackend,
    OCRPageResult,
    get_ocr_backend,
    release_shared_ocr_backend,
)

logger = logging.getLogger(__name__)


def ingest_document(file_path: str) -> List[Dict[str, Any]]:
    """
    Load a document and return a list of page-level dicts.

    Each dict:
      page       : int (1-based)
      text       : str (full page text)
      is_ocr     : bool
      headings   : List[str]
      page_mode  : str ("NATIVE_DIGITAL", "SCANNED_OR_PHOTO", "HYBRID")
      ocr_tables : List[Dict[str, Any]] (tables recovered during OCR)
    """
    path = Path(file_path)
    _validate_file(path)

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _ingest_pdf(path)
    elif suffix == ".docx":
        return _ingest_docx(path)
    elif suffix in (".jpg", ".jpeg", ".png"):
        return _ingest_image(path)
    else:
        raise ValueError(f"Unsupported format: {suffix}")


def _render_pdf_page_image(
    pdf_path: Path, page_number: int, dpi: Optional[int] = None
) -> Optional[Image.Image]:
    """
    Render a single PDF page to a PIL Image at specified DPI via PyMuPDF.
    Eliminates external OS binary dependency on Poppler.
    """
    target_dpi = dpi or config.ocr.render_dpi
    try:
        import fitz

        with fitz.open(str(pdf_path)) as doc:
            page = doc[page_number - 1]
            zoom = target_dpi / 72.0
            mat = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            return img
    except Exception as exc:
        logger.warning(
            "PyMuPDF rendering failed for page %d (%s). Trying pdf2image fallback.",
            page_number,
            exc,
        )
        try:
            from pdf2image import convert_from_path

            images = convert_from_path(
                str(pdf_path),
                dpi=target_dpi,
                first_page=page_number,
                last_page=page_number,
            )
            return images[0] if images else None
        except Exception as p_exc:
            logger.error("All rasterizers failed for page %d: %s", page_number, p_exc)
            return None


def _deskew_image_cv2(gray_img: Any) -> Any:
    """Deskew a grayscale OpenCV image using minAreaRect orientation detection."""
    try:
        import cv2

        inv = cv2.bitwise_not(gray_img)
        thresh = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        coords = cv2.findNonZero(thresh)
        if coords is not None and len(coords) > 50:
            box = cv2.minAreaRect(coords)
            angle = box[-1]
            if angle < -45:
                angle = -(90 + angle)
            elif angle > 45:
                angle = -(angle - 90)
            else:
                angle = -angle

            if 0.5 <= abs(angle) <= 45.0:
                h, w = gray_img.shape[:2]
                center = (w // 2, h // 2)
                rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
                gray_img = cv2.warpAffine(
                    gray_img,
                    rot_mat,
                    (w, h),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE,
                )
    except Exception as exc:
        logger.debug("cv2 deskew skipped: %s", exc)
    return gray_img


def _preprocess_image(img: Image.Image) -> Image.Image:
    """
    Preprocessing pipeline for OCR quality improvement.
    Handles EXIF orientation, deskewing, CLAHE contrast enhancement, and noise reduction.
    """
    img = ImageOps.exif_transpose(img)
    img_gray = img.convert("L")

    try:
        import cv2
        import numpy as np

        gray_np = np.array(img_gray)

        if config.ocr.deskew:
            gray_np = _deskew_image_cv2(gray_np)

        if config.ocr.contrast_enhance:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray_np = clahe.apply(gray_np)

        if config.ocr.denoise:
            gray_np = cv2.medianBlur(gray_np, 3)

        return Image.fromarray(gray_np)

    except Exception as exc:
        logger.debug("OpenCV preprocessing unavailable (%s). Using PIL fallback.", exc)
        if config.ocr.contrast_enhance:
            enhancer = ImageEnhance.Contrast(img_gray)
            img_gray = enhancer.enhance(2.0)
        if config.ocr.denoise:
            img_gray = img_gray.filter(ImageFilter.MedianFilter(size=3))
        return img_gray


def recognize_image(img: Image.Image, *, page_number: int = 1, backend: Optional[BaseOCRBackend] = None) -> OCRPageResult:
    """Common orientation, preprocessing and OCR path for uploads and scans."""
    return (backend or get_ocr_backend()).extract_page(_preprocess_image(img), page_num=page_number)


def _process_scanned_page(
    pdf_path: Path, page_number: int, backend: BaseOCRBackend
) -> OCRPageResult:
    """Render and OCR a scanned or photo page."""
    img = _render_pdf_page_image(pdf_path, page_number, dpi=config.ocr.render_dpi)
    if img is None:
        return OCRPageResult(text="", tables=[], layout_blocks=[])

    from .hindi import needs_schedule_retry

    result = recognize_image(img, page_number=page_number, backend=backend)
    # One independent pass on noisy schedule pages only. Keep the first transcript.
    if result.engine == "tesseract" and needs_schedule_retry(result.text):
        try:
            retry_image = _render_pdf_page_image(pdf_path, page_number, dpi=300)
            if retry_image is not None:
                result.schedule_retry = backend.extract_page(retry_image, page_num=page_number).text
        except Exception:
            logger.warning("Schedule OCR retry failed on page %s", page_number, exc_info=True)
    return result


def _process_hybrid_page(
    pdf_path: Path,
    page_number: int,
    native_text: str,
    headings: List[str],
    image_bboxes: List[List[float]],
    backend: BaseOCRBackend,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Process a hybrid page: preserves native text and extracts OCR text & tables
    from embedded scanned/photographed image regions (such as stamped annexures).
    """
    rendered_page = _render_pdf_page_image(pdf_path, page_number, dpi=config.ocr.render_dpi)
    if rendered_page is None or not image_bboxes:
        return native_text, []

    # Scale PDF point coordinates to pixels at the configured render resolution.
    scale = config.ocr.render_dpi / 72.0
    crop_texts: List[Tuple[float, str]] = []
    crop_tables: List[Dict[str, Any]] = []

    for idx, bbox in enumerate(image_bboxes, start=1):
        x0, y0, x1, y1 = [int(v * scale) for v in bbox]
        # Guard against zero or inverted dimensions
        if x1 <= x0 + 10 or y1 <= y0 + 10:
            continue
        crop = rendered_page.crop((
            max(0, x0),
            max(0, y0),
            min(rendered_page.width, x1),
            min(rendered_page.height, y1),
        ))
        crop_res = recognize_image(crop, page_number=page_number, backend=backend)
        if crop_res.text.strip():
            crop_texts.append((float(y0), crop_res.text.strip()))
        crop_tables.extend(crop_res.tables)

    crop_texts.sort(key=lambda item: item[0])
    combined_parts = [native_text] + [ct[1] for ct in crop_texts]
    full_text = "\n\n".join(part for part in combined_parts if part.strip()).strip()

    return full_text, crop_tables


def _ingest_pdf(path: Path) -> List[Dict[str, Any]]:
    """
    PDF ingestion with Page-Level Adaptive OCR Router:
      1. Inspect each page with PyMuPDF for selectable text count and embedded image coverage.
      2. Route NATIVE_DIGITAL pages to fast text extraction.
      3. Route SCANNED_OR_PHOTO pages (including watermarked scans) to active OCR backend at 200 DPI.
      4. Route HYBRID pages to native extraction + crop OCR for stamped annexures.
    """
    backend = get_ocr_backend()
    final_pages: List[Dict[str, Any]] = []

    try:
        import fitz

        doc = fitz.open(str(path))
        total_pages = len(doc)
        logger.info(
            "Adaptive OCR Router: inspecting %s (%d pages) with backend '%s'",
            path.name,
            total_pages,
            config.ocr.ocr_backend,
        )

        page_meta: List[Dict[str, Any]] = []

        for page_idx in range(total_pages):
            page_num = page_idx + 1
            page = doc[page_idx]

            blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE).get("blocks", [])
            text_parts: List[str] = []
            headings: List[str] = []

            for block in blocks:
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        span_text = span.get("text", "").strip()
                        if not span_text:
                            continue
                        text_parts.append(span_text)
                        font_size = span.get("size", 0)
                        flags = span.get("flags", 0)
                        is_bold = bool(flags & 2**4)
                        if (font_size > 12 or is_bold) and len(span_text) < 150:
                            headings.append(span_text)

            native_text = "\n".join(text_parts).strip()
            selectable_chars = len(native_text)

            page_area = max(1.0, float(page.rect.get_area()))
            image_infos = page.get_image_info(xrefs=False)
            image_bboxes: List[List[float]] = []
            total_image_area = 0.0

            for info in image_infos:
                b = info.get("bbox")
                if b and len(b) == 4:
                    area = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
                    total_image_area += area
                    image_bboxes.append(list(b))

            image_coverage = min(1.0, max(0.0, total_image_area / page_area))

            if (
                selectable_chars >= config.ocr.min_native_chars
                and image_coverage < config.ocr.max_native_image_coverage
            ):
                mode = "NATIVE_DIGITAL"
            elif (
                selectable_chars < config.ocr.min_native_chars
                or image_coverage >= config.ocr.scanned_image_coverage_threshold
            ):
                mode = "SCANNED_OR_PHOTO"
            else:
                mode = "HYBRID"

            page_meta.append({
                "page": page_num,
                "native_text": native_text,
                "headings": headings,
                "mode": mode,
                "image_bboxes": image_bboxes,
                "selectable_chars": selectable_chars,
                "image_coverage": image_coverage,
            })

        doc.close()

        scanned_indices = [pm for pm in page_meta if pm["mode"] == "SCANNED_OR_PHOTO"]
        hybrid_indices = [pm for pm in page_meta if pm["mode"] == "HYBRID"]

        logger.info(
            "Page breakdown for %s: %d NATIVE_DIGITAL, %d SCANNED_OR_PHOTO, %d HYBRID",
            path.name,
            total_pages - len(scanned_indices) - len(hybrid_indices),
            len(scanned_indices),
            len(hybrid_indices),
        )

        ocr_results: Dict[int, OCRPageResult] = {}

        if scanned_indices:
            if backend.is_gpu or config.ocr.ocr_backend != "tesseract":
                for pm in scanned_indices:
                    res = _process_scanned_page(path, pm["page"], backend)
                    ocr_results[pm["page"]] = res
            else:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=config.ocr.max_workers
                ) as executor:
                    future_map = {
                        executor.submit(
                            _process_scanned_page, path, pm["page"], backend
                        ): pm["page"]
                        for pm in scanned_indices
                    }
                    for fut in concurrent.futures.as_completed(future_map):
                        p = future_map[fut]
                        try:
                            ocr_results[p] = fut.result()
                        except Exception as exc:
                            logger.error("OCR failed on page %d: %s", p, exc)
                            ocr_results[p] = OCRPageResult(text="", tables=[], layout_blocks=[])

        for pm in page_meta:
            p_num = pm["page"]
            mode = pm["mode"]

            if mode == "NATIVE_DIGITAL":
                final_pages.append({
                    "page": p_num,
                    "text": pm["native_text"],
                    "is_ocr": False,
                    "headings": pm["headings"],
                    "page_mode": mode,
                    "ocr_tables": [],
                })
            elif mode == "SCANNED_OR_PHOTO":
                res = ocr_results.get(p_num) or OCRPageResult(text="", tables=[], layout_blocks=[])
                final_pages.append({
                    "page": p_num,
                    "text": res.text,
                    "is_ocr": True,
                    "headings": pm["headings"],
                    "page_mode": mode,
                    "ocr_tables": res.tables,
                    "ocr_engine": res.engine,
                    "schedule_retry": res.schedule_retry,
                    "ocr_layout": res.layout_blocks,
                })
            else:  # HYBRID
                merged_text, hybrid_tables = _process_hybrid_page(
                    path,
                    p_num,
                    pm["native_text"],
                    pm["headings"],
                    pm["image_bboxes"],
                    backend,
                )
                final_pages.append({
                    "page": p_num,
                    "text": merged_text,
                    "is_ocr": True,
                    "headings": pm["headings"],
                    "page_mode": mode,
                    "ocr_tables": hybrid_tables,
                })

        logger.info(
            "Ingested %s: %d total pages (%d text, %d OCR/hybrid)",
            path.name,
            len(final_pages),
            sum(1 for p in final_pages if not p["is_ocr"]),
            sum(1 for p in final_pages if p["is_ocr"]),
        )
        return final_pages

    except ImportError:
        logger.warning("PyMuPDF not available. Falling back to pdfplumber pipeline.")
        return _ingest_pdf_pdfplumber_fallback(path)
    finally:
        release_shared_ocr_backend()


def _ingest_pdf_pdfplumber_fallback(path: Path) -> List[Dict[str, Any]]:
    """Emergency fallback using pdfplumber if fitz is not installed."""
    import pdfplumber

    backend = get_ocr_backend()
    raw_pages: List[Dict[str, Any]] = []

    try:
        with pdfplumber.open(str(path)) as pdf:
            for idx, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                if len(text.strip()) < config.ocr.min_native_chars:
                    res = _process_scanned_page(path, idx, backend)
                    raw_pages.append({
                        "page": idx,
                        "text": res.text,
                        "is_ocr": True,
                        "headings": [],
                        "page_mode": "SCANNED_OR_PHOTO",
                        "ocr_tables": res.tables,
                        "ocr_engine": res.engine,
                        "ocr_layout": res.layout_blocks,
                    })
                else:
                    raw_pages.append({
                        "page": idx,
                        "text": text,
                        "is_ocr": False,
                        "headings": [],
                        "page_mode": "NATIVE_DIGITAL",
                        "ocr_tables": [],
                    })
    finally:
        release_shared_ocr_backend()

    return raw_pages


def _ingest_docx(path: Path) -> List[Dict[str, Any]]:
    """Extract text from DOCX."""
    from docx import Document

    doc = Document(str(path))
    parts: List[str] = []

    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text)

    full_text = "\n".join(parts)
    logger.info("Ingested DOCX: %s (%d text blocks)", path.name, len(parts))
    return [{
        "page": 1,
        "text": full_text,
        "is_ocr": False,
        "headings": [],
        "page_mode": "NATIVE_DIGITAL",
        "ocr_tables": [],
    }]


def _ingest_image(path: Path) -> List[Dict[str, Any]]:
    """Load a standalone image, apply EXIF transpose, preprocess, and OCR."""
    backend = get_ocr_backend()
    try:
        with Image.open(str(path)) as raw_img:
            ocr_res = recognize_image(raw_img, backend=backend)
            logger.info("Ingested image: %s (%d chars via %s)", path.name, len(ocr_res.text), config.ocr.ocr_backend)
            return [{
                "page": 1,
                "text": ocr_res.text,
                "is_ocr": True,
                "headings": [],
                "page_mode": "SCANNED_OR_PHOTO",
                "ocr_tables": ocr_res.tables,
                "ocr_engine": ocr_res.engine,
                "ocr_layout": ocr_res.layout_blocks,
            }]
    finally:
        release_shared_ocr_backend()


def _validate_file(path: Path) -> None:
    """Fail fast on invalid inputs."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > config.max_file_size_mb:
        raise ValueError(
            f"File too large ({size_mb:.1f} MB). Max: {config.max_file_size_mb} MB"
        )

    if path.suffix.lower() not in config.supported_formats:
        raise ValueError(
            f"Unsupported format '{path.suffix}'. "
            f"Supported: {', '.join(config.supported_formats)}"
        )
