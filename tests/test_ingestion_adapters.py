"""Tests for Phase 4B ingestion adapters: ZIP expansion and spreadsheet reading.

All tests use generated in-memory fixtures.  No real documents are required.
"""
from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# Helpers — fixture generators
# ---------------------------------------------------------------------------

def _make_zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _make_xlsx_bytes(sheets: dict[str, list[list]]) -> bytes:
    """Create a minimal XLSX in memory using openpyxl."""
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    first = True
    for sheet_name, rows in sheets.items():
        if first:
            ws = wb.active
            ws.title = sheet_name
            first = False
        else:
            ws = wb.create_sheet(title=sheet_name)
        for row in rows:
            ws.append(row)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _make_csv_bytes(rows: list[list], delimiter=",") -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=delimiter)
    for row in rows:
        writer.writerow(row)
    return buf.getvalue().encode("utf-8")


# ---------------------------------------------------------------------------
# ZIP expansion tests
# ---------------------------------------------------------------------------

class TestSafeZip:

    @pytest.fixture()
    def tmp_out(self, tmp_path):
        return tmp_path / "expanded"

    def test_accepts_pdf_member(self, tmp_out):
        from ingestion.safe_zip import expand_zip
        z = _make_zip({"bid.pdf": b"%PDF-1.7 test"})
        result = expand_zip(z, output_dir=tmp_out, display_name="archive.zip")
        members = result["members"]
        accepted = [m for m in members if m["status"] == "accepted"]
        assert len(accepted) == 1
        assert accepted[0]["display_name"] == "bid.pdf"

    def test_rejects_unsupported_extension(self, tmp_out):
        from ingestion.safe_zip import expand_zip
        z = _make_zip({"macro.doc": b"binary doc"})
        result = expand_zip(z, output_dir=tmp_out)
        m = result["members"][0]
        assert m["status"] == "unsupported"
        assert ".doc" in m["reason"]

    def test_rejects_path_traversal(self, tmp_out):
        from ingestion.safe_zip import expand_zip
        z = _make_zip({"../../etc/passwd": b"root:x:0:0"})
        result = expand_zip(z, output_dir=tmp_out)
        m = result["members"][0]
        assert m["status"] == "quarantined"
        assert "unsafe" in m["reason"].lower() or "path" in m["reason"].lower()

    def test_deduplicates_identical_content(self, tmp_out):
        from ingestion.safe_zip import expand_zip
        same_bytes = b"%PDF-1.7 same content"
        z = _make_zip({
            "copy1.pdf": same_bytes,
            "copy2.pdf": same_bytes,
        })
        result = expand_zip(z, output_dir=tmp_out)
        statuses = {m["display_name"]: m["status"] for m in result["members"]}
        # One accepted, one duplicate
        accepted = [n for n, s in statuses.items() if s == "accepted"]
        duplicates = [n for n, s in statuses.items() if s == "duplicate"]
        assert len(accepted) == 1
        assert len(duplicates) == 1

    def test_different_files_same_name_both_accepted(self, tmp_out):
        from ingestion.safe_zip import expand_zip
        # Different content, same basename (can't happen in one ZIP but different paths)
        z = _make_zip({
            "docs/bid.pdf": b"%PDF-1.7 version A",
            "annexures/bid.pdf": b"%PDF-1.7 version B",
        })
        result = expand_zip(z, output_dir=tmp_out)
        accepted = [m for m in result["members"] if m["status"] == "accepted"]
        assert len(accepted) == 2

    def test_nested_zip_within_limit(self, tmp_out):
        from ingestion.safe_zip import expand_zip
        inner = _make_zip({"inner.pdf": b"%PDF-1.7 nested"})
        outer = _make_zip({"nested.zip": inner, "outer.pdf": b"%PDF-1.7 outer"})
        result = expand_zip(outer, output_dir=tmp_out, max_nesting=2)
        all_accepted = [m for m in result["members"] if m["status"] == "accepted"]
        # outer.pdf + inner.pdf both accepted
        display_names = {m["display_name"] for m in all_accepted}
        assert "outer.pdf" in display_names
        assert "inner.pdf" in display_names

    def test_nested_zip_exceeds_limit_quarantined(self, tmp_out):
        from ingestion.safe_zip import expand_zip
        inner = _make_zip({"deep.pdf": b"%PDF deep"})
        outer = _make_zip({"nested.zip": inner})
        result = expand_zip(outer, output_dir=tmp_out, max_nesting=0)
        quarantined = [m for m in result["members"] if m["status"] == "quarantined"]
        assert len(quarantined) >= 1
        assert "depth" in quarantined[0]["reason"].lower() or "limit" in quarantined[0]["reason"].lower()

    def test_oversized_member_rejected(self, tmp_out):
        from ingestion.safe_zip import expand_zip
        z = _make_zip({"big.pdf": b"x" * 100})
        result = expand_zip(z, output_dir=tmp_out, max_member_bytes=50)
        m = result["members"][0]
        assert m["status"] == "quarantined"
        assert "MiB" in m["reason"] or "limit" in m["reason"]

    def test_total_bytes_limit(self, tmp_out):
        from ingestion.safe_zip import expand_zip
        z = _make_zip({
            "a.pdf": b"x" * 60,
            "b.pdf": b"y" * 60,
        })
        result = expand_zip(z, output_dir=tmp_out, max_total_bytes=100)
        statuses = [m["status"] for m in result["members"]]
        # At least one should be quarantined due to total limit
        assert "quarantined" in statuses

    def test_too_many_entries_returns_error(self, tmp_out):
        from ingestion.safe_zip import expand_zip
        members = {f"file_{i}.pdf": b"%PDF test" for i in range(10)}
        z = _make_zip(members)
        result = expand_zip(z, output_dir=tmp_out, max_entries=5)
        assert "error" in result
        assert "10" in result["error"]

    def test_corrupt_zip_returns_error(self, tmp_out):
        from ingestion.safe_zip import expand_zip
        result = expand_zip(b"not a zip file", output_dir=tmp_out)
        assert "error" in result

    def test_archive_lineage_recorded(self, tmp_out):
        from ingestion.safe_zip import expand_zip
        z = _make_zip({"bid.pdf": b"%PDF-1.7"})
        result = expand_zip(z, output_dir=tmp_out, display_name="outer.zip",
                            archive_lineage=["parent.zip"])
        m = result["members"][0]
        assert "outer.zip" in m["archive_lineage"]
        assert "parent.zip" in m["archive_lineage"]

    def test_unsupported_file_reports_reason(self, tmp_out):
        from ingestion.safe_zip import expand_zip
        z = _make_zip({"file.rar": b"Rar!"})
        result = expand_zip(z, output_dir=tmp_out)
        m = result["members"][0]
        assert m["status"] == "unsupported"
        assert m["reason"]  # must have a human-readable reason


# ---------------------------------------------------------------------------
# Spreadsheet tests
# ---------------------------------------------------------------------------

class TestXLSXReader:

    def test_reads_cell_values(self):
        from ingestion.spreadsheet import read_xlsx
        xlsx = _make_xlsx_bytes({"Sheet1": [
            ["Item", "Quantity", "Unit Price"],
            ["Laptop", 10, 50000],
            ["Mouse", 20, 500],
        ]})
        blocks = read_xlsx(xlsx, document_id="doc_01")
        assert len(blocks) > 0
        # Check a known cell
        f1 = next((b for b in blocks if b["locator"]["range"] == "A1"), None)
        assert f1 is not None
        assert f1["raw_text"] == "Item"
        assert f1["kind"] == "spreadsheet"
        assert f1["method"] == "cell"

    def test_zero_preserved_separately_from_blank(self):
        from ingestion.spreadsheet import read_xlsx
        xlsx = _make_xlsx_bytes({"Sheet1": [
            ["Value"],
            [0],       # row 2: zero
            [None],    # row 3: blank
        ]})
        blocks = read_xlsx(xlsx, document_id="doc_01")
        b2 = next(b for b in blocks if b["locator"]["row"] == 2 and b["locator"]["col"] == 1)
        b3 = next(b for b in blocks if b["locator"]["row"] == 3 and b["locator"]["col"] == 1)
        assert b2["typed_value"] == 0
        assert b3["typed_value"] is None

    def test_block_id_format(self):
        from ingestion.spreadsheet import read_xlsx
        xlsx = _make_xlsx_bytes({"BOQ": [["Header"], ["Value"]]})
        blocks = read_xlsx(xlsx, document_id="doc_02")
        assert all(b["block_id"].startswith("doc_02:sheet_") for b in blocks)
        # Verify one specific block ID
        b = next(b for b in blocks if b["locator"]["range"] == "A1")
        assert b["block_id"] == "doc_02:sheet_1:A1"

    def test_header_context_attached(self):
        from ingestion.spreadsheet import read_xlsx
        xlsx = _make_xlsx_bytes({"Sheet1": [
            ["Item", "Qty"],
            ["Widget", 5],
        ]})
        blocks = read_xlsx(xlsx, document_id="doc_03")
        b = next(b for b in blocks if b["locator"]["row"] == 2 and b["locator"]["col"] == 2)
        assert b["context"] == "Qty"

    def test_validation_field_is_source_verified(self):
        from ingestion.spreadsheet import read_xlsx
        xlsx = _make_xlsx_bytes({"S": [["A"], [1]]})
        blocks = read_xlsx(xlsx, document_id="doc_04")
        assert all(b["validation"] == "source_verified" for b in blocks)

    def test_multiple_sheets(self):
        from ingestion.spreadsheet import read_xlsx
        xlsx = _make_xlsx_bytes({
            "Sheet1": [["A"]],
            "Sheet2": [["B"]],
        })
        blocks = read_xlsx(xlsx, document_id="doc_05")
        sheets_found = {b["locator"]["sheet"] for b in blocks}
        assert "Sheet1" in sheets_found
        assert "Sheet2" in sheets_found


class TestCSVReader:

    def test_reads_rows_and_columns(self):
        from ingestion.spreadsheet import read_csv
        data = _make_csv_bytes([
            ["Item", "Quantity", "Price"],
            ["Laptop", "10", "50000"],
        ])
        blocks = read_csv(data, document_id="doc_csv")
        assert len(blocks) == 6  # 2 rows × 3 cols
        b = next(b for b in blocks if b["locator"]["row"] == 1 and b["locator"]["col"] == 1)
        assert b["raw_text"] == "Item"

    def test_leading_zero_preserved(self):
        from ingestion.spreadsheet import read_csv
        data = _make_csv_bytes([["Code", "Name"], ["00123", "Widget"]])
        blocks = read_csv(data, document_id="doc_lz")
        code_cell = next(b for b in blocks if b["locator"]["row"] == 2 and b["locator"]["col"] == 1)
        assert code_cell["raw_text"] == "00123"

    def test_tab_delimiter_detected(self):
        from ingestion.spreadsheet import read_csv
        data = "Col1\tCol2\nA\tB\n".encode("utf-8")
        blocks = read_csv(data, document_id="doc_tab")
        assert len(blocks) == 4
        assert blocks[0]["detected_delimiter"] == "\t"

    def test_header_context_in_data_rows(self):
        from ingestion.spreadsheet import read_csv
        data = _make_csv_bytes([["EMD Amount", "Currency"], ["31200", "INR"]])
        blocks = read_csv(data, document_id="doc_ctx")
        emd_cell = next(b for b in blocks if b["locator"]["row"] == 2 and b["locator"]["col"] == 1)
        assert emd_cell["context"] == "EMD Amount"

    def test_blank_cell_is_none_typed_value(self):
        from ingestion.spreadsheet import read_csv
        data = _make_csv_bytes([["A", "B"], ["x", ""]])
        blocks = read_csv(data, document_id="doc_blank")
        blank = next(b for b in blocks if b["locator"]["row"] == 2 and b["locator"]["col"] == 2)
        assert blank["typed_value"] is None


# ---------------------------------------------------------------------------
# Classifier tests
# ---------------------------------------------------------------------------

class TestClassifier:

    def test_amendment_classified_high_confidence(self):
        from ingestion.classifier import classify_role
        r = classify_role(
            display_name="corrigendum_1.pdf",
            text_sample="Corrigendum No. 1 to NIT GEM/2026/B/123",
        )
        assert r["role"] == "amendment"
        assert r["confidence"] == "high"

    def test_boq_sheet_name_wins(self):
        from ingestion.classifier import classify_role
        r = classify_role(
            display_name="financial.xlsx",
            sheet_names=["BOQ", "Cover Sheet"],
        )
        assert r["role"] == "financial_boq"

    def test_unknown_when_no_signals(self):
        from ingestion.classifier import classify_role
        r = classify_role(display_name="document.pdf", text_sample="")
        assert r["role"] == "unknown"

    def test_foreign_tender_warning(self):
        from ingestion.classifier import classify_role
        r = classify_role(
            display_name="bid.pdf",
            text_sample="Invitation to Bid ITB World Bank procurement",
        )
        assert "foreign_tender" in r["warnings"]

    def test_filename_is_weak_evidence(self):
        """A filename alone gives low confidence."""
        from ingestion.classifier import classify_role
        r = classify_role(display_name="terms.pdf", text_sample="")
        # May or may not classify; confidence must not be high for filename-only
        assert r["confidence"] in ("low", "medium", "unknown")
