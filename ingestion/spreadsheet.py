"""Spreadsheet ingestion adapters for TenderAudit.

Reads XLSX (openpyxl), XLS (xlrd 2.x read-only) and CSV (stdlib) into a
list of ``SourceBlock``-compatible dicts without executing any formulas,
macros or external relationships.

Design rules
------------
* Never evaluate formulas.  Cached cell values are read as-is and marked
  ``cached_value_potentially_stale=True``.  A cell with a formula and no
  cache is represented as ``raw_text="=..."`` and ``typed_value=None``.
* Zero is preserved separately from missing/blank.  A blank cell produces
  ``typed_value=None``; a cell with the numeric value 0 produces
  ``typed_value=0``.
* Merged cells: the top-left cell carries the value; other cells in the
  merge are marked ``merged_into`` pointing at the top-left address.
* Hidden sheets are recorded with ``visible=False``; their contents are
  still read and marked accordingly.
* Leading zeros in identifiers: when a cell is formatted as text in XLSX
  (data_type=="s") we keep the string exactly.
* Every source block carries ``document_id``, ``sheet``, ``range`` (A1
  notation), ``row`` and ``col`` (1-indexed) for citation.

Returned structure for a single cell block::

    {
        "document_id": str,       # caller-supplied opaque ID
        "block_id": str,          # "{document_id}:sheet_{n}:{cell_ref}"
        "kind": "spreadsheet",
        "locator": {
            "sheet": str,
            "range": str,         # e.g. "F12"
            "header_range": str | None,
            "row": int,
            "col": int,
        },
        "raw_text": str,          # exact string from cell or "" for blank
        "typed_value": Any,       # Python-typed value or None
        "has_formula": bool,
        "cached_value_potentially_stale": bool,
        "context": str | None,    # header / column-label text
        "method": "cell",
        "validation": "source_verified",
        "visible": bool,          # False when sheet is hidden
        "merged_into": str | None,
    }
"""
from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

from .legacy_hindi import display_cell


def _col_letter(n: int) -> str:
    """Convert 1-based column index to Excel column letters (A, B, … AA)."""
    result = ""
    while n > 0:
        n, rem = divmod(n - 1, 26)
        result = chr(65 + rem) + result
    return result


def _cell_ref(row: int, col: int) -> str:
    return f"{_col_letter(col)}{row}"


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


_EXCEL_DECIMALS_RE = re.compile(r"\.([0]+)")


def _format_cell_value(value: Any, number_format: Optional[str]) -> tuple[str, Any]:
    """Preserve authored decimal precision from Excel number_format without float loss."""
    if value is None:
        return "", None
    if isinstance(value, bool) or isinstance(value, str):
        return str(value), value
    if isinstance(value, (int, float)):
        from decimal import Decimal, ROUND_HALF_UP

        dec = Decimal(str(value))
        fmt = (number_format or "").split(";")[0]
        # Strip quoted literals so text inside quotes doesn't match decimals
        fmt_clean = re.sub(r'"[^"]*"', "", fmt)
        m = _EXCEL_DECIMALS_RE.search(fmt_clean)
        if m:
            places = len(m.group(1))
            q = Decimal(10) ** -places
            dec_q = dec.quantize(q, rounding=ROUND_HALF_UP)
            return format(dec_q, "f"), str(dec_q)
        return str(value), value
    return str(value), value


# ---------------------------------------------------------------------------
# XLSX reader (openpyxl)
# ---------------------------------------------------------------------------

def read_xlsx(
    path: str | Path | bytes,
    document_id: str = "doc",
    *,
    max_rows: int = 2000,
    max_cols: int = 60,
    max_cells: int = 30000,
) -> list[dict]:
    """Read all sheets of an XLSX workbook into source blocks.

    Formulas are never evaluated.  ``data_only=True`` reads cached values
    where available.  External links and macros are not loaded.
    """
    try:
        import openpyxl
    except ImportError as exc:
        raise ImportError(
            "openpyxl is required to read XLSX files. "
            "Install it with: pip install openpyxl"
        ) from exc

    if isinstance(path, bytes):
        source = io.BytesIO(path)
    else:
        source = str(path)

    # data_only=True reads cached formula results where available.
    # keep_links=False prevents loading external workbook links.
    wb = openpyxl.load_workbook(
        source, data_only=True, keep_links=False, read_only=True
    )
    # We need a second pass to detect formulas (data_only strips them).
    # Load once more without data_only to find which cells have formulas.
    if isinstance(source, io.BytesIO):
        source.seek(0)
    wb_formulas = openpyxl.load_workbook(
        source, data_only=False, keep_links=False, read_only=True
    )

    blocks: list[dict] = []

    for sheet_index, (sheet_name, formula_sheet_name) in enumerate(
        zip(wb.sheetnames, wb_formulas.sheetnames), start=1
    ):
        ws = wb[sheet_name]
        ws_f = wb_formulas[formula_sheet_name]

        # Sheet visibility
        state = getattr(ws, "sheet_state", "visible")
        visible = state in ("visible", None)

        # Build merged-cell map: cell_ref → top-left cell_ref
        merged_map: dict[str, str] = {}
        try:
            for merge_range in ws.merged_cells.ranges:
                cells = list(merge_range.cells)
                top_left = _cell_ref(cells[0][0], cells[0][1])
                for r, c in cells[1:]:
                    merged_map[_cell_ref(r, c)] = top_left
        except AttributeError:
            pass  # read-only mode may not expose merged_cells

        header_row: dict[int, str] = {}
        cell_count = 0

        try:
            row_iter = ws.iter_rows(max_row=max_rows, max_col=max_cols)
            f_row_iter = ws_f.iter_rows(max_row=max_rows, max_col=max_cols)
        except Exception:
            continue

        for row_idx, (row_cells, f_row_cells) in enumerate(zip(row_iter, f_row_iter), start=1):
            if row_idx == 1:
                for col_idx, cell in enumerate(row_cells, start=1):
                    header_row[col_idx] = _safe_str(cell.value)

            for col_idx, (cell, formula_cell) in enumerate(zip(row_cells, f_row_cells), start=1):
                cell_count += 1
                if cell_count > max_cells:
                    break

                ref = _cell_ref(row_idx, col_idx)

                font_name = getattr(getattr(cell, "font", None), "name", None)
                formula_val = formula_cell.value
                has_formula = isinstance(formula_val, str) and formula_val.startswith("=")
                cached_val = cell.value

                num_fmt = getattr(cell, "number_format", None)
                if has_formula:
                    if cached_val is not None:
                        raw_text, typed_value = _format_cell_value(cached_val, num_fmt)
                        stale = True
                    else:
                        raw_text = _safe_str(formula_val)
                        typed_value = None
                        stale = True
                else:
                    if cached_val is not None:
                        raw_text, typed_value = _format_cell_value(cached_val, num_fmt)
                    else:
                        raw_text, typed_value = "", None
                    stale = False

                block_id = f"{document_id}:sheet_{sheet_index}:{ref}"

                blocks.append({
                    "document_id": document_id,
                    "block_id": block_id,
                    "kind": "spreadsheet",
                    "locator": {
                        "sheet": sheet_name,
                        "range": ref,
                        "header_range": _cell_ref(1, col_idx) if row_idx > 1 else None,
                        "row": row_idx,
                        "col": col_idx,
                    },
                    "raw_text": raw_text,
                    "display_text": display_cell(raw_text, font_name),
                    "font_name": font_name,
                    "typed_value": typed_value,
                    "has_formula": has_formula,
                    "formula_text": formula_val if has_formula else None,
                    "number_format": getattr(cell, "number_format", None),
                    "cached_value_potentially_stale": stale,
                    "context": header_row.get(col_idx, "") or None,
                    "method": "cell",
                    "validation": "source_verified",
                    "visible": visible,
                    "merged_into": merged_map.get(ref),
                })

            if cell_count > max_cells:
                break

    wb.close()
    wb_formulas.close()
    return blocks


# ---------------------------------------------------------------------------
# XLS reader (xlrd 2.x — read-only, no macro support)
# ---------------------------------------------------------------------------

def read_xls(
    path: str | Path | bytes,
    document_id: str = "doc",
) -> list[dict]:
    """Read all sheets of a legacy XLS workbook into source blocks.

    xlrd 2.x reads .xls only (not .xlsx or .xlsb).  Formulas are stored as
    their cached numeric/string results in XLS binary format; xlrd always
    returns these values so there is no separate formula text available.
    All values from xlrd are treated as potentially stale for transparency.

    xlrd does not expose merged-cell information in a way that maps cleanly
    to cell addresses in v2; merged_into is set to None for all XLS cells.
    """
    try:
        import xlrd
    except ImportError as exc:
        raise ImportError(
            "xlrd is required to read XLS files. "
            "Install it with: pip install xlrd"
        ) from exc

    if isinstance(path, bytes):
        wb = xlrd.open_workbook(file_contents=path, formatting_info=True)
    else:
        wb = xlrd.open_workbook(str(path), formatting_info=True)

    blocks: list[dict] = []

    for sheet_index in range(wb.nsheets):
        ws = wb.sheet_by_index(sheet_index)
        sheet_name = ws.name

        # xlrd visibility: 0=visible, 1=hidden, 2=very hidden
        try:
            visibility = wb.sheet_visibility(sheet_index)
            visible = visibility == 0
        except Exception:
            visible = True

        header_row = {
            col: ws.cell_value(0, col) if ws.nrows > 0 else ""
            for col in range(ws.ncols)
        }

        for row in range(ws.nrows):
            for col in range(ws.ncols):
                cell = ws.cell(row, col)
                import xlrd as _xlrd
                raw_text = _safe_str(cell.value) if cell.value != "" else ""
                # XLS cell types: 0=empty, 1=text, 2=number, 3=date, 4=bool, 5=error, 6=blank
                if cell.ctype in (_xlrd.XL_CELL_EMPTY, _xlrd.XL_CELL_BLANK):
                    typed_value = None
                elif cell.ctype == _xlrd.XL_CELL_NUMBER:
                    typed_value = cell.value
                elif cell.ctype == _xlrd.XL_CELL_TEXT:
                    typed_value = str(cell.value)
                elif cell.ctype == _xlrd.XL_CELL_BOOLEAN:
                    typed_value = bool(cell.value)
                elif cell.ctype == _xlrd.XL_CELL_DATE:
                    # Return raw serial date float; caller can convert
                    typed_value = cell.value
                else:
                    typed_value = None

                font_name = wb.font_list[wb.xf_list[cell.xf_index].font_index].name if cell.xf_index is not None else None
                ref = _cell_ref(row + 1, col + 1)
                block_id = f"{document_id}:sheet_{sheet_index + 1}:{ref}"
                header_text = _safe_str(header_row.get(col, "")) if row > 0 else None

                blocks.append({
                    "document_id": document_id,
                    "block_id": block_id,
                    "kind": "spreadsheet",
                    "locator": {
                        "sheet": sheet_name,
                        "range": ref,
                        "header_range": _cell_ref(1, col + 1) if row > 0 else None,
                        "row": row + 1,
                        "col": col + 1,
                    },
                    "raw_text": raw_text,
                    "display_text": display_cell(raw_text, font_name),
                    "font_name": font_name,
                    "typed_value": typed_value,
                    "column_hidden": bool(getattr(ws.colinfo_map.get(col), "hidden", False)),
                    "has_formula": False,          # xlrd 2 does not expose formulas
                    "cached_value_potentially_stale": True,  # XLS always cached
                    "context": header_text or None,
                    "method": "cell",
                    "validation": "source_verified",
                    "visible": visible,
                    "merged_into": None,           # xlrd 2 does not expose merge coords
                })

    return blocks


# ---------------------------------------------------------------------------
# CSV reader
# ---------------------------------------------------------------------------

_ENCODING_CANDIDATES = ("utf-8-sig", "utf-8", "latin-1", "cp1252")
_DELIMITERS = (",", ";", "\t", "|")


def read_csv(
    path: str | Path | bytes,
    document_id: str = "doc",
) -> list[dict]:
    """Read a CSV file conservatively into source blocks.

    Encoding detection tries utf-8-sig (BOM), utf-8, latin-1 and cp1252 in
    order.  Delimiter detection uses csv.Sniffer over the first 4 KiB.

    Leading zeros in text fields are preserved as strings.  Numeric values are
    kept as strings here too — the caller (evidence extraction) can apply
    domain-specific numeric interpretation.

    Returns one block per cell, tagged with its row and column number so
    citations remain exact.
    """
    if isinstance(path, bytes):
        raw = path
    else:
        raw = Path(path).read_bytes()

    # Encoding detection
    text = None
    detected_encoding = "utf-8"
    for enc in _ENCODING_CANDIDATES:
        try:
            text = raw.decode(enc)
            detected_encoding = enc
            break
        except (UnicodeDecodeError, LookupError):
            continue

    if text is None:
        try:
            import chardet
            result = chardet.detect(raw)
            enc = result.get("encoding") or "latin-1"
            text = raw.decode(enc, errors="replace")
            detected_encoding = enc
        except ImportError:
            text = raw.decode("latin-1", errors="replace")

    # Delimiter detection
    sample = text[:4096]
    delimiter = ","
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        # Fallback: pick delimiter with the most occurrences in the sample
        counts = {d: sample.count(d) for d in _DELIMITERS}
        delimiter = max(counts, key=counts.get)  # type: ignore[arg-type]

    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    rows = list(reader)

    blocks: list[dict] = []
    header_row = rows[0] if rows else []

    for row_idx, row in enumerate(rows, start=1):
        for col_idx, cell_value in enumerate(row, start=1):
            ref = _cell_ref(row_idx, col_idx)
            block_id = f"{document_id}:csv:{ref}"
            context = header_row[col_idx - 1] if row_idx > 1 and col_idx <= len(header_row) else None

            blocks.append({
                "document_id": document_id,
                "block_id": block_id,
                "kind": "spreadsheet",
                "locator": {
                    "sheet": "CSV",
                    "range": ref,
                    "header_range": _cell_ref(1, col_idx) if row_idx > 1 else None,
                    "row": row_idx,
                    "col": col_idx,
                },
                "raw_text": cell_value,
                "typed_value": cell_value or None,  # None for blank
                "has_formula": False,
                "cached_value_potentially_stale": False,
                "context": context or None,
                "method": "cell",
                "validation": "source_verified",
                "visible": True,
                "merged_into": None,
                "detected_encoding": detected_encoding,
                "detected_delimiter": delimiter,
            })

    return blocks
