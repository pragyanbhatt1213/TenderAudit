"""Compare local OCR on identical page images. Measures transcription only."""
import argparse
from importlib.metadata import version
import json
import re
import statistics
import tempfile
import time
import unicodedata
import zipfile
from pathlib import Path

from PIL import Image

from tender_extraction.ingestion import _render_pdf_page_image, _preprocess_image
from tender_extraction.config import config
from tender_extraction.ocr_backends import get_ocr_backend, release_shared_ocr_backend


def normalize(text):
    text = unicodedata.normalize("NFC", text).casefold()
    return re.sub(r"\s+", "", text.translate(str.maketrans("०१२३४५६७८९", "0123456789")))


def present(text, label):
    # Reject e.g. 8% as a match within 18%, or 15:00 within 115:00.
    token = normalize(label)
    if not token:
        raise ValueError("Empty OCR target")
    left = r"(?<!\d)" if token[0].isdigit() else ""
    right = r"(?!\d)" if token[-1].isdigit() else ""
    return bool(re.search(left + re.escape(token) + right, normalize(text)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--input-dir", type=Path, help="Directory containing source ZIPs and PDFs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engines", nargs="+", choices=["tesseract", "paddle"], default=["tesseract", "paddle"])
    args = parser.parse_args()
    samples = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    if not samples or any(not case["targets"] for case in samples):
        parser.error("Provide at least one target per sample")
    if args.labels.resolve() == args.output.resolve():
        parser.error("Output would overwrite labels")
    results = {}
    for case in samples:
        path = (args.input_dir or args.labels.parent) / case["file"]
        if path.resolve() == args.output.resolve():
            parser.error("Output would overwrite a source document")
    with tempfile.TemporaryDirectory() as tmp:
        for engine in args.engines:
            rows = []
            backend = get_ocr_backend(engine)
            for index, case in enumerate(samples):
                path = (args.input_dir or args.labels.parent) / case["file"]
                if "member" in case:
                    with zipfile.ZipFile(path) as archive:
                        info = archive.getinfo(case["member"])
                        if info.file_size > 64 * 1024**2:
                            raise ValueError("Benchmark PDF exceeds 64 MiB")
                        path = Path(tmp) / "input.pdf"
                        path.write_bytes(archive.read(info))
                page = case["page"]
                if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    if page != 1:
                        parser.error("Photos have just one page")
                    with Image.open(path) as photo:
                        image = photo.copy()
                        image.thumbnail((4096, 4096))
                else:
                    image = _render_pdf_page_image(path, page)
                if image is None:
                    raise ValueError(f"Cannot render sample {index}")
                image = _preprocess_image(image)
                start = time.perf_counter()
                result = backend.extract_page(image, page_num=page)
                elapsed = round(time.perf_counter() - start, 3)
                if result.engine != engine:
                    raise RuntimeError(f"{engine} fell back to {result.engine} on sample {index}. Score rejected.")
                checks = {key: present(result.text, label) for key, label in case["targets"].items()}
                rows.append(dict(sample=index, page=page, seconds=elapsed, checks=checks))
                print(engine, rows[-1], flush=True)
            release_shared_ocr_backend()
            package = "paddleocr" if engine == "paddle" else "pytesseract"
            results[engine] = dict(pages=rows, dpi=config.ocr.render_dpi, languages=config.ocr.lang,
                                   package=package, package_version=version(package),
                                   hits=sum(sum(r["checks"].values()) for r in rows),
                                   total=sum(len(r["checks"]) for r in rows),
                                   first_seconds=rows[0]["seconds"],
                                   warm_median_seconds=statistics.median(r["seconds"] for r in rows[1:]) if len(rows)>1 else None,
                                   median_seconds=statistics.median(r["seconds"] for r in rows))
            args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
