"""Reusable eligibility clause segmentation for bilingual tender documents.

Segments page text into clause records carrying the original verbatim text,
a normalized matching form, the detected section heading, page number and
clause index.  Works for English, Hindi and mixed clauses, numbered clauses,
sub-clauses, bullet points and OCR-introduced line noise.

The original evidence text is never replaced by the normalized form.
"""
from __future__ import annotations

import re
from typing import Iterable, Optional

# Heading families that route clause extraction (English + Hindi).
SECTION_HEADINGS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("eligibility", re.compile(r"(?i)eligibility\s+criteria|pre-?qualification\s+criteria|qualification\s+requirements")),
    ("eligibility", re.compile(r"(?i)bidder\s+qualification|technical\s+qualification")),
    ("experience", re.compile(r"(?i)experience\s+criteria|past\s+experience")),
    ("financial", re.compile(r"(?i)financial\s+eligibility|bidder\s+turnover|annual\s+turnover")),
    ("terms", re.compile(r"(?i)additional\s+terms\s+and\s+conditions|special\s+terms\s+and\s+conditions|terms\s*&?\s*conditions")),
    ("documents", re.compile(r"(?i)documents?\s+required|document\s+required\s+from\s+seller|mandatory\s+documents?|checklist")),
    ("eligibility", re.compile("पात्रता शर्तें|अर्हता की शर्तें|निविदादाता की पात्रता")),
    ("technical", re.compile("तकनीकी अर्हता|तकनीकी विनिर्देश")),
    ("financial", re.compile("वित्तीय अर्हता|वित्तीय पात्रता")),
    ("experience", re.compile("अनुभव")),
    ("documents", re.compile("आवश्यक अभिलेख|अनिवार्य दस्तावेज|निविदा की शर्तें")),
)

_NUMBERED_START = re.compile(r"^\s*(?:\(?\d{1,2}[.)]|[ivx]{1,4}[.)]|•|[-–*])\s+", re.I)
_DEVANAGARI_NUMBERED = re.compile(r"^\s*[कखगघ]?[०-९]{1,3}[.)]\s+")
_MAX_CLAUSE_CHARS = 1800


def _heading_for(line: str, current: str) -> str:
    for family, pattern in SECTION_HEADINGS:
        if pattern.search(line):
            return f"{family}:{line.strip()[:120]}"
    return current


def _compact(text: str) -> str:
    return " ".join((text or "").split())


def segment_page_clauses(
    page_text: str,
    *,
    document_id: str,
    page: int,
    clause_offset: int = 0,
) -> list[dict]:
    """Segment one page's text into clause records.

    Records keep the original line-joined text verbatim in ``text`` and a
    whitespace-normalised copy in ``normalized``.  Numbered markers start new
    clauses even without a blank line, so multi-line numbered sub-clauses stay
    intact while unrelated numbered clauses stay separate.
    """
    clauses: list[dict] = []
    current_heading = "unknown"
    buffer: list[tuple[str, int, int]] = []

    def flush(index: int) -> None:
        if not buffer:
            return
        start = buffer[0][1]
        end = buffer[-1][2]
        raw = page_text[start:end]
        leading = len(raw) - len(raw.lstrip())
        trailing = len(raw) - len(raw.rstrip())
        start += leading
        end -= trailing
        original = page_text[start:end]
        if original:
            clauses.append({
                "document_id": document_id,
                "page": page,
                "clause_index": clause_offset + index,
                "heading": current_heading,
                "text": original,
                "normalized": _compact(original),
                "source_start": start,
                "source_end": end,
            })
        buffer.clear()

    cursor = 0
    for raw_line in (page_text or "").splitlines(keepends=True):
        line_end = cursor + len(raw_line.rstrip("\r\n"))
        line = page_text[cursor:line_end].strip()
        if not line:
            flush(len(clauses))
            cursor += len(raw_line)
            continue
        current_heading = _heading_for(line, current_heading)
        starts_new = bool(
            _NUMBERED_START.match(line)
            or _DEVANAGARI_NUMBERED.match(line)
        )
        prospective = "\n".join([item[0] for item in buffer] + [line])
        if starts_new or len(prospective) > _MAX_CLAUSE_CHARS:
            flush(len(clauses))
        buffer.append((line, cursor, line_end))
        cursor += len(raw_line)

    flush(len(clauses))
    return clauses


def segment_pages(
    pages: Iterable[dict],
    *,
    document_id: str,
) -> list[dict]:
    """Segment every page of a document into one ordered clause list."""
    clauses: list[dict] = []
    offset = 0
    for item in pages:
        page_no = int(item.get("page") or 1)
        raw = item.get("text") or item.get("raw_text") or ""
        page_clauses = segment_page_clauses(
            raw, document_id=document_id, page=page_no, clause_offset=offset
        )
        clauses.extend(page_clauses)
        offset += len(page_clauses)
    return clauses
