"""
ocr_backends.py — Pluggable OCR & Layout Backend Abstraction.

Supports:
  1. PaddleStructureBackend ("paddle") — PP-OCRv5 or legacy PP-Structure.
  2. UnlimitedOCR2Backend (GPU mode: "unlimited_ocr") — baidu/Unlimited-OCR-2 multi-page model.
  3. TesseractBackend (fallback: "tesseract") — CPU-safe PyTesseract OCR.
"""

from __future__ import annotations

import html.parser
import logging
import os
import shutil
import threading
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from tender_extraction.config import config

logger = logging.getLogger(__name__)

_LOCAL_TESSDATA = Path(__file__).resolve().parents[1] / "tessdata"
_TESSDATA_LOCK = threading.Lock()


def _tessdata_directories(tesseract_cmd: str) -> List[Path]:
    candidates = []
    prefix = os.environ.get("TESSDATA_PREFIX")
    if prefix:
        candidates.extend((Path(prefix), Path(prefix) / "tessdata"))

    executable = shutil.which(tesseract_cmd) or tesseract_cmd
    candidates.extend((
        Path(executable).expanduser().parent / "tessdata",
        Path(r"C:\Program Files\Tesseract-OCR\tessdata"),
        Path("/usr/share/tesseract-ocr/5/tessdata"),
        Path("/usr/share/tesseract-ocr/4.00/tessdata"),
        Path("/usr/share/tessdata"),
    ))
    return list(dict.fromkeys(path for path in candidates if path != _LOCAL_TESSDATA))


def _download_traineddata(language: str, destination: Path) -> None:
    url = (
        "https://github.com/tesseract-ocr/tessdata_fast/raw/main/"
        f"{language}.traineddata"
    )
    temporary_path = destination.with_suffix(".traineddata.download")
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            with temporary_path.open("wb") as target:
                shutil.copyfileobj(response, target)
        if temporary_path.stat().st_size < 1024:
            raise RuntimeError(f"Downloaded {language}.traineddata is unexpectedly small.")
        temporary_path.replace(destination)
        logger.info("Downloaded Tesseract language data: %s", destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def _ensure_tesseract_language_data_unlocked(tesseract_cmd: str) -> None:
    _LOCAL_TESSDATA.mkdir(parents=True, exist_ok=True)
    system_dirs = _tessdata_directories(tesseract_cmd)

    for language in ("eng", "hin"):
        local_path = _LOCAL_TESSDATA / f"{language}.traineddata"
        if local_path.is_file():
            continue

        installed_path = next(
            (
                directory / local_path.name
                for directory in system_dirs
                if (directory / local_path.name).is_file()
            ),
            None,
        )
        try:
            if installed_path is not None:
                shutil.copy2(installed_path, local_path)
            else:
                _download_traineddata(language, local_path)
        except (OSError, RuntimeError, urllib.error.URLError) as exc:
            logger.warning(
                "Could not prepare Tesseract %s language data (%s). "
                "OCR will try any language packs already installed.",
                language,
                exc,
            )

    if (_LOCAL_TESSDATA / "eng.traineddata").is_file():
        os.environ["TESSDATA_PREFIX"] = str(_LOCAL_TESSDATA)


def _ensure_tesseract_language_data(tesseract_cmd: str) -> None:
    """Make English and Hindi traineddata available without requiring an admin install."""
    with _TESSDATA_LOCK:
        _ensure_tesseract_language_data_unlocked(tesseract_cmd)


@dataclass
class OCRPageResult:
    """Standardized output from any OCR/layout backend."""
    text: str
    tables: List[Dict[str, Any]] = field(default_factory=list)
    layout_blocks: List[Dict[str, Any]] = field(default_factory=list)
    engine: str = ""
    schedule_retry: str = ""


class _HTMLTableParser(html.parser.HTMLParser):
    """Simple, dependency-free HTML table parser converting HTML to headers and rows."""

    def __init__(self):
        super().__init__()
        self.tables: List[Dict[str, Any]] = []
        self._current_table: Optional[Dict[str, Any]] = None
        self._current_row: List[str] = []
        self._current_cell: List[str] = []
        self._in_th = False
        self._in_td = False

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]):
        tag = tag.lower()
        if tag == "table":
            self._current_table = {"headers": [], "rows": []}
        elif tag == "tr" and self._current_table is not None:
            self._current_row = []
        elif tag == "th":
            self._in_th = True
            self._current_cell = []
        elif tag == "td":
            self._in_td = True
            self._current_cell = []

    def handle_endtag(self, tag: str):
        tag = tag.lower()
        if tag in ("th", "td"):
            cell_text = " ".join("".join(self._current_cell).split()).strip()
            self._current_row.append(cell_text)
            self._in_th = False
            self._in_td = False
        elif tag == "tr" and self._current_table is not None:
            if self._current_row and any(c for c in self._current_row):
                # If table headers are not yet set and row came from <th>, use as headers
                if not self._current_table["headers"] and any(self._in_th for _ in [1]):
                    self._current_table["headers"] = self._current_row
                elif not self._current_table["headers"]:
                    self._current_table["headers"] = self._current_row
                else:
                    self._current_table["rows"].append(self._current_row)
            self._current_row = []
        elif tag == "table" and self._current_table is not None:
            if self._current_table["headers"] or self._current_table["rows"]:
                self.tables.append(self._current_table)
            self._current_table = None

    def handle_data(self, data: str):
        if self._in_th or self._in_td:
            self._current_cell.append(data)


def parse_html_tables(html_str: str) -> List[Dict[str, Any]]:
    """Parse HTML table strings into [{headers: [...], rows: [[...]]}]."""
    if not html_str or "<table" not in html_str.lower():
        return []
    try:
        parser = _HTMLTableParser()
        parser.feed(html_str)
        return parser.tables
    except Exception as exc:
        logger.debug("Failed to parse HTML table: %s", exc)
        return []


class BaseOCRBackend(ABC):
    """Abstract base class for pluggable OCR and layout engines."""

    is_gpu: bool = False

    @abstractmethod
    def extract_page(self, image: Image.Image, page_num: int = 1) -> OCRPageResult:
        """Process a single image and return structured OCR text and tables."""
        pass

    def extract_pages_batch(
        self, images: List[Tuple[int, Image.Image]]
    ) -> List[OCRPageResult]:
        """Process multiple pages in batch. Default processes sequentially."""
        return [self.extract_page(img, page_num=p) for p, img in images]

    def release(self) -> None:
        """Release models, GPU memory, and cached tensors."""
        pass


class TesseractBackend(BaseOCRBackend):
    """
    Zero-GPU fallback using PyTesseract.
    Handles 'eng+hin' with graceful fallback to 'eng' if Hindi traineddata is missing.
    """

    def __init__(self, tesseract_cmd: Optional[str] = None, lang: Optional[str] = None):
        import pytesseract

        self.tesseract_cmd = tesseract_cmd or config.ocr.tesseract_cmd
        self.lang = lang or config.ocr.lang
        pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd
        self._verified_lang: Optional[str] = None
        self._language_lock = threading.Lock()

    def _get_working_lang(self, image: Image.Image) -> str:
        with self._language_lock:
            if self._verified_lang is not None:
                return self._verified_lang

            import pytesseract

            if "hin" in self.lang.lower():
                _ensure_tesseract_language_data(self.tesseract_cmd)

            lang_candidates = [self.lang]
            if "+" in self.lang:
                lang_candidates.append("eng")

            working_lang = "eng"
            for candidate in lang_candidates:
                try:
                    probe_crop = image.crop((0, 0, min(image.width, 50), min(image.height, 50)))
                    pytesseract.image_to_string(probe_crop, lang=candidate)
                    working_lang = candidate
                    break
                except Exception as exc:
                    logger.warning(
                        "Tesseract language '%s' unavailable (%s). Trying fallback.",
                        candidate,
                        exc,
                    )

            self._verified_lang = working_lang
            logger.info("Tesseract backend initialized with language: %s", self._verified_lang)
            return self._verified_lang

    def extract_page(self, image: Image.Image, page_num: int = 1) -> OCRPageResult:
        import pytesseract

        pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd
        active_lang = self._get_working_lang(image)
        try:
            text = pytesseract.image_to_string(
                image, lang=active_lang, config="--oem 3 --psm 6"
            ).strip()
        except Exception as exc:
            logger.error("Tesseract extraction failed on page %d: %s", page_num, exc)
            text = ""

        return OCRPageResult(text=text, engine="tesseract")


class PaddleStructureBackend(BaseOCRBackend):
    """
    PaddleOCR 3.x uses the mobile detector and a single bilingual recognizer.
    Older installations retain their PP-Structure table path.
    Falls back gracefully to TesseractBackend if paddleocr is not installed.
    """

    def __init__(self):
        self._engine = None
        self._is_structure = False
        self._fallback_backend: Optional[BaseOCRBackend] = None
        self._hindi_engine = None
        self._v3 = False
        self._lock = threading.Lock()

    def _predict_v3(self, image: Image.Image) -> OCRPageResult:
        import numpy as np

        bgr = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        blocks = []
        for page in self._engine.predict(bgr):
            for text, score, box in zip(page["rec_texts"], page["rec_scores"], page["rec_boxes"], strict=True):
                if text.strip():
                    blocks.append({
                        "type": "text", "text": text.strip(), "confidence": float(score),
                        "bbox": [int(x) for x in box], "coordinate_space": "processed_pixels",
                    })
        return OCRPageResult(text="\n".join(b["text"] for b in blocks),
                             layout_blocks=blocks, engine="paddle")

    def _init_hindi_engine(self) -> None:
        if self._hindi_engine is not None or "hin" not in config.ocr.lang.lower():
            return
        try:
            from paddleocr import PaddleOCR

            self._hindi_engine = PaddleOCR(
                use_angle_cls=True,
                lang="devanagari",
                show_log=False,
            )
        except Exception as exc:
            logger.warning("Hindi PaddleOCR initialization failed: %s", exc)

    def _extract_hindi_text(self, image: Any) -> str:
        if self._hindi_engine is None:
            return ""
        try:
            result = self._hindi_engine.ocr(image, cls=True)
            lines = []
            for page_result in result or []:
                for line in page_result or []:
                    if len(line) >= 2 and isinstance(line[1], (list, tuple)):
                        text = str(line[1][0]).strip()
                        if any("\u0900" <= char <= "\u097f" for char in text):
                            lines.append(text)
            return "\n".join(lines)
        except Exception as exc:
            logger.debug("Hindi PaddleOCR failed: %s", exc)
            return ""

    def _retry_with_tesseract(self, image: Image.Image, page_num: int) -> OCRPageResult:
        if self._fallback_backend is None:
            self._fallback_backend = TesseractBackend()
        logger.warning(
            "PaddleOCR returned no text for page %d; retrying with Tesseract.",
            page_num,
        )
        return self._fallback_backend.extract_page(image, page_num=page_num)

    def _init_engine(self):
        if self._engine is not None or self._fallback_backend is not None:
            return

        try:
            import paddleocr
            if int(paddleocr.__version__.split(".")[0]) >= 3:
                # The Devanagari dictionary includes Latin letters and digits.
                # Appending a second English pass duplicates mixed-language lines.
                model = "devanagari" if "hin" in config.ocr.lang.lower() else "en"
                self._engine = paddleocr.PaddleOCR(
                    text_detection_model_name="PP-OCRv5_mobile_det",
                    text_recognition_model_name=f"{model}_PP-OCRv5_mobile_rec",
                    use_doc_orientation_classify=False, use_doc_unwarping=False,
                    use_textline_orientation=False, enable_mkldnn=False,
                    device="cpu", cpu_threads=4,
                )
                self._v3 = True
                return

            from paddleocr import PPStructure

            self._engine = PPStructure(
                table=True,
                ocr=True,
                show_log=False,
                lang="ch" if "chi" in config.ocr.lang else "en",
            )
            self._is_structure = True
            self._init_hindi_engine()
            logger.info("Initialized PaddleStructure (PPStructure) layout engine.")
        except ImportError:
            try:
                from paddleocr import PaddleOCR

                self._engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
                self._is_structure = False
                self._init_hindi_engine()
                logger.info("PPStructure not found; initialized standard PaddleOCR.")
            except Exception as exc:
                logger.warning(
                    "PaddleOCR initialization unavailable (%s). Falling back to Tesseract backend.",
                    exc,
                )
                self._fallback_backend = TesseractBackend()
        except Exception as exc:
            logger.warning(
                "Failed to initialize paddleocr engine (%s). Falling back to Tesseract backend.",
                exc,
            )
            self._fallback_backend = TesseractBackend()

    def extract_page(self, image: Image.Image, page_num: int = 1) -> OCRPageResult:
        with self._lock:
            return self._extract(image, page_num)

    def _extract(self, image: Image.Image, page_num: int) -> OCRPageResult:
        self._init_engine()
        if self._engine is None and self._fallback_backend is not None:
            return self._fallback_backend.extract_page(image, page_num=page_num)

        if self._v3:
            try:
                result = self._predict_v3(image)
                if result.text:
                    return result
            except Exception as exc:
                logger.warning("PaddleOCR prediction failed on page %d: %s", page_num, exc)
            return self._retry_with_tesseract(image, page_num)

        import numpy as np

        img_np = np.array(image.convert("RGB"))

        try:
            if self._is_structure:
                result = self._engine(img_np)
                text_parts: List[str] = []
                tables_out: List[Dict[str, Any]] = []
                layout_blocks: List[Dict[str, Any]] = []

                for block_idx, block in enumerate(result or [], start=1):
                    block_type = block.get("type", "").lower()
                    block_res = block.get("res", {})
                    bbox = block.get("bbox", None)

                    if block_type == "table":
                        html_table = block_res.get("html", "")
                        parsed_tables = parse_html_tables(html_table)
                        for tbl_idx, pt in enumerate(parsed_tables, start=1):
                            table_id = f"ocr_table_p{page_num:03d}_{block_idx:02d}_{tbl_idx:02d}"
                            headers = pt.get("headers", [])
                            rows = pt.get("rows", [])
                            if headers or rows:
                                tables_out.append({
                                    "table_id": table_id,
                                    "page": page_num,
                                    "headers": headers,
                                    "rows": rows,
                                    "bbox": bbox,
                                    "raw": block,
                                })
                                # Also append markdown/text view to running text
                                header_str = " | ".join(headers)
                                row_strs = [" | ".join(r) for r in rows]
                                text_parts.append(f"[Table: {header_str}]\n" + "\n".join(row_strs))
                    else:
                        # Text / title block
                        if isinstance(block_res, list):
                            block_texts = []
                            for line in block_res:
                                if isinstance(line, dict) and "text" in line:
                                    block_texts.append(line["text"])
                                elif isinstance(line, (list, tuple)) and len(line) >= 2:
                                    # standard OCR format: [coords, (text, score)]
                                    sub = line[1]
                                    if isinstance(sub, (list, tuple)) and sub:
                                        block_texts.append(str(sub[0]))
                                    else:
                                        block_texts.append(str(sub))
                            if block_texts:
                                full_block = " ".join(block_texts)
                                text_parts.append(full_block)
                                layout_blocks.append({
                                    "type": block_type,
                                    "bbox": bbox,
                                    "text": full_block,
                                })

                full_text = "\n\n".join(text_parts).strip()
                hindi_text = self._extract_hindi_text(img_np)
                if hindi_text:
                    full_text = "\n\n".join(
                        part for part in (full_text, hindi_text) if part
                    )
                if not full_text:
                    return self._retry_with_tesseract(image, page_num)
                return OCRPageResult(
                    text=full_text,
                    tables=tables_out,
                    layout_blocks=layout_blocks,
                    engine="paddle",
                )
            else:
                # Standard PaddleOCR output: list of [[coords], [text, score]]
                ocr_res = self._engine.ocr(img_np, cls=True)
                lines: List[str] = []
                for page_res in ocr_res or []:
                    for line in page_res or []:
                        if len(line) >= 2 and isinstance(line[1], (list, tuple)):
                            lines.append(str(line[1][0]))
                full_text = "\n".join(lines).strip()
                hindi_text = self._extract_hindi_text(img_np)
                if hindi_text:
                    full_text = "\n".join(
                        part for part in (full_text, hindi_text) if part
                    )
                if not full_text:
                    return self._retry_with_tesseract(image, page_num)
                return OCRPageResult(text=full_text, engine="paddle")

        except Exception as exc:
            logger.error("PaddleStructure extraction failed on page %d: %s", page_num, exc)
            fallback = TesseractBackend()
            return fallback.extract_page(image, page_num=page_num)

    def release(self) -> None:
        self._v3 = False
        self._engine = None
        self._hindi_engine = None
        if self._fallback_backend is not None:
            self._fallback_backend.release()
            self._fallback_backend = None


class UnlimitedOCR2Backend(BaseOCRBackend):
    """
    Optional GPU Vision-Language OCR backend using baidu/Unlimited-OCR-2.
    Supports multi-page batch inference so split tables remain unified.
    """

    is_gpu: bool = True

    def __init__(self, model_name: str = "baidu/Unlimited-OCR-2"):
        self.model_name = model_name
        self._model = None
        self._tokenizer = None

    def _init_model(self):
        if self._model is not None:
            return

        import torch
        from transformers import AutoModel, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError(
                "UnlimitedOCR2Backend requires CUDA GPU support. "
                "Set OCR_BACKEND='paddle' or 'tesseract' for CPU operation."
            )

        logger.info("Loading %s on CUDA in bfloat16...", self.model_name)
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True
        )
        self._model = (
            AutoModel.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
            )
            .cuda()
            .eval()
        )

    def extract_page(self, image: Image.Image, page_num: int = 1) -> OCRPageResult:
        results = self.extract_pages_batch([(page_num, image)])
        return results[0] if results else OCRPageResult(text="", tables=[], layout_blocks=[])

    def extract_pages_batch(
        self, images: List[Tuple[int, Image.Image]]
    ) -> List[OCRPageResult]:
        if not images:
            return []

        import torch

        self._init_model()
        pil_images = [img.convert("RGB") for _, img in images]
        page_nums = [p for p, _ in images]

        with torch.inference_mode():
            try:
                if hasattr(self._model, "infer_multi"):
                    raw_outputs = self._model.infer_multi(self._tokenizer, pil_images)
                elif hasattr(self._model, "infer"):
                    raw_outputs = [self._model.infer(self._tokenizer, img) for img in pil_images]
                else:
                    raw_outputs = [""] * len(images)
            except Exception as exc:
                logger.error("Unlimited-OCR-2 inference error: %s", exc)
                raw_outputs = [""] * len(images)

        results: List[OCRPageResult] = []
        for p, raw_text in zip(page_nums, raw_outputs):
            # Parse any markdown or HTML tables produced in the raw output
            tables = parse_html_tables(raw_text)
            tables_out = []
            for t_idx, tbl in enumerate(tables, start=1):
                tables_out.append({
                    "table_id": f"unlimited_table_p{p:03d}_{t_idx:02d}",
                    "page": p,
                    "headers": tbl.get("headers", []),
                    "rows": tbl.get("rows", []),
                    "bbox": None,
                    "raw": tbl,
                })
            results.append(
                OCRPageResult(
                    text=raw_text.strip(),
                    tables=tables_out,
                    layout_blocks=[],
                    engine="unlimited_ocr",
                )
            )

        return results

    def release(self) -> None:
        """Explicitly release model and tokenizer references and purge VRAM."""
        import gc
        import torch

        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("Released UnlimitedOCR2Backend model & purged CUDA memory.")


_shared_backend: Optional[BaseOCRBackend] = None
_shared_backend_name: Optional[str] = None


def get_ocr_backend(backend_name: Optional[str] = None) -> BaseOCRBackend:
    """Factory creating or retrieving the configured OCR backend."""
    global _shared_backend, _shared_backend_name

    target_name = (backend_name or config.ocr.ocr_backend).lower()

    if _shared_backend is not None and _shared_backend_name == target_name:
        return _shared_backend

    if _shared_backend is not None:
        _shared_backend.release()
        _shared_backend = None

    if target_name == "paddle":
        _shared_backend = PaddleStructureBackend()
    elif target_name == "unlimited_ocr":
        _shared_backend = UnlimitedOCR2Backend()
    elif target_name == "tesseract":
        _shared_backend = TesseractBackend()
    else:
        logger.warning(
            "Unknown OCR backend '%s'. Defaulting to Tesseract.",
            target_name,
        )
        _shared_backend = TesseractBackend()

    _shared_backend_name = target_name
    return _shared_backend


def release_shared_ocr_backend() -> None:
    """Global cleanup helper called between pipeline stages."""
    global _shared_backend, _shared_backend_name
    if _shared_backend is not None:
        _shared_backend.release()
        _shared_backend = None
        _shared_backend_name = None
