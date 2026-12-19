"""Format ingestion adapters for TenderAudit Phase 4.

Each adapter turns a supported file type into a list of ``SourceBlock`` objects
that carry a stable locator, raw text, normalised text and extraction metadata.

Supported:
  PDF, DOCX, images (JPG/JPEG/PNG) — reused from tender_extraction
  XLSX / XLS — new
  CSV          — new
  ZIP          — safe expansion into member files, then recursive dispatch

Explicitly deferred (reported to the user, never silently skipped):
  Binary DOC, RAR, 7z, password-protected archives, macros, remote URLs.
"""
from .safe_zip import expand_zip        # noqa: F401
from .spreadsheet import read_xlsx, read_xls, read_csv  # noqa: F401
from .classifier import classify_role   # noqa: F401
