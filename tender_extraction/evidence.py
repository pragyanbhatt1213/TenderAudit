"""Read labelled PDF rows independently of retrieval and reconcile with model output."""
from collections import defaultdict
from datetime import datetime
from .hindi import notice_fields
from decimal import Decimal, ROUND_HALF_UP
import logging
from pathlib import Path
import re

import fitz

from .normalization import parse_inr_amount
from .schemas import ExtractionResult, FieldEvidence, SourceCitation

logger = logging.getLogger(__name__)
NUMBER = r"\d[\d,]*(?:\.\d+)?"
MONEY = rf"(?:₹|Rs\.?|INR)?\s*({NUMBER}(?:\s*(?:lakhs?|lacs?|crores?|thousand))?)(?![\d,.]|\s*%)"
DATE = r"(\d{1,2}[-./]\d{1,2}[-./]\d{4}\s+\d\d?:\d\d(?::\d\d)?)"
TURNOVER = "min_avg_annual_turnover"
EXPERIENCE = "min_experience_years"
DEADLINE = "submission_deadline"
EMD = "emd_amount"
GROUPS = {
    "metadata": (
        DEADLINE, "tender_id", "bid_opening_date", "bid_validity_days",
        "buyer", "tender_description", "ministry", "department", "organization",
    ),
    "eligibility_criteria": (TURNOVER, EXPERIENCE),
    "emd_and_exemptions": (EMD, "emd_required", "epbg_percentage"),
}
# Capture only the value adjacent to a known label. Keep annual and average
# turnover separate since some annexures require each year to qualify.
def _written_date(text):
    try:
        return datetime.strptime(text.lower(), "%d %B %Y till %H%M hrs").isoformat(timespec="minutes")
    except ValueError:
        return None


RULES = [
    # Hindi scan labels anchor the amount even when OCR corrupts the rupee
    # glyph. Keep the per-year minimum distinct from a three-year average.
    (EMD, r"धरोहर(?: की धनराशि)?\s*\(EMD\)\s*(?:के रूप में|से सम्बन्धित धनराशि)\s*(?:रू0?|रु\.?|[A-Z]{1,2})?\s*" + MONEY, parse_inr_amount),
    (TURNOVER, r"Minimum Average Annual Turnover of the bidder\s*(?:\(For (?:the last )?\d+ (?:Financial )?Years\))?\s*" + MONEY, parse_inr_amount),
    (EXPERIENCE, r"Years of Past Experience Required for same/similar (?:service|product|work)s?\s+(\d+)\s+Year(?:\s*\(s\)|s)?", int),
    (EXPERIENCE, r"should have experience in [^.;]{1,90} for a minimum period of (one|\d+) years?\b", lambda s: 1 if s.lower() == "one" else int(s)),
    ("years_in_business", r"should have been in existence in India for the last (\d+) years", int),
    ("emd_required", r"EMD Details?.{0,40}?Required\s*[:\-]?\s*(Yes|No)\b", lambda s: s.lower() == "yes"),
    (EMD, r"(?:Earnest Money Deposit/Bid Security|EMD Amount(?: in INR)?)\s*[:\-]?\s*" + MONEY, parse_inr_amount),
    ("epbg_percentage", r"ePBG Percentage\s*\(%\)\s*(\d+(?:\.\d+)?)", float),
    ("epbg_months", r"Duration of ePBG required \(Months\)[.:]?\s*(\d+)", int),
    ("estimated_bid_value", r"Estimated Bid Value in INR\s*(?:\(Inclusive of all taxes\))?\s*" + MONEY, parse_inr_amount),
    ("contract_period", r"Contract Period\s+(\d+\s+(?:Year|Month|Day)(?:\(s\)|s)?(?:\s+\d+\s+(?:Year|Month|Day)(?:\(s\)|s)?){0,2})", str),
    (DEADLINE, r"Bid End Date/Time\s*[:]?\s*" + DATE, str),
    (DEADLINE, r"Last Date & Time of Submission of Bid \(Online\)\s+(\d+ [a-z]+ \d{4} till \d{4} Hrs)", _written_date),
    (
        DEADLINE,
        r"(?:Bid\s+Submission\s+Closing\s+Date(?:\s*&\s*Time)?|Last\s+Date\s+(?:&|and)?\s*Time\s+(?:for|of)\s+(?:online\s+)?(?:Bid\s+)?Submission|Tender\s+Closing\s+Date(?:\s*&\s*Time)?)\s*[:\-]?\s*"
        r"(\d{1,2}[-./]\d{1,2}[-./]\d{4}(?:\s+(?:at|upto)?\s*\d{1,2}:\d{2}(?::\d{2})?(?:\s*Hrs\.?)?)?)",
        str,
    ),
    (EMD, r"(?:रू0?|रु\.?|₹)\s*(\d[\d,]*(?:\.\d+)?)\s*/?-?\s*(?:की\s+एफ\s*डी\s*आर|बंधक|धरोहर)", parse_inr_amount),
    ("bid_opening_date", r"Bid Opening Date/Time\s*" + DATE, str),
    ("bid_validity_days", r"Bid Offer Validity \(From End Date\)\s+(\d+)\s*\(Days\)", int),
    ("tender_id", r"Bid Number\s*:\s*(GEM/\d{4}/[A-Z]+/\d+)", str),
    ("annual_turnover", r"Annual turnover of the bidder should not be less than\s*" + MONEY, parse_inr_amount),
    ("local_office", r"Local office or branch in ([A-Za-z ]{2,50})\.", str),
    ("vehicle_registration", r"vehicle (?:so provided )?(?:should|shall) have ([A-Z]{2}\s*\d{2}) registration", str),
]


def _compact(text):
    return " ".join((text or "").split())


def _percentage(base, rate):
    return int((base * Decimal(rate) / 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _cell_text(page, cell_bbox, fallback: str) -> str:
    """Read table cell text in spatial reading order via get_textbox when bbox exists."""
    if cell_bbox:
        try:
            txt = _compact(page.get_textbox(cell_bbox))
            if txt:
                return txt
        except Exception:
            pass
    return _compact(fallback)


def _table_fields(page, text, add):
    if not re.search(r"estimated\s*cost", text, re.I) or not re.search(r"EMD|earnest money deposit", text, re.I):
        return
    for table in page.find_tables().tables:
        rows = table.extract()
        if len(rows) < 2:
            continue
        headers = [
            _cell_text(page, table.rows[0].cells[col], h).lower()
            for col, h in enumerate(rows[0])
        ]
        for row_index, row in enumerate(rows[1:], 1):
            values = [
                _cell_text(page, table.rows[row_index].cells[col], cell)
                for col, cell in enumerate(row)
            ]
            costs = []
            for h, v in zip(headers, values):
                if "estimated cost" in h and ("₹" in h or "rs" in h or "inr" in h or "duties" in h or "( )" in h or "₹" in v):
                    m = re.match(rf"₹?\s*({NUMBER}(?:\s*(?:lakhs?|crores?|lacs?|thousand))?)(?=\s*(?:$|/|\(?including))", v, re.I)
                    if m:
                        costs.append(m)
            base = None
            if len(costs) == 1 and costs[0]:
                raw_cost = costs[0][1]
                if re.search(r"lakh|crore|lac|thousand", raw_cost, re.I):
                    parsed = parse_inr_amount(raw_cost)
                    if parsed is not None:
                        base = Decimal(parsed)
                elif parse_inr_amount(raw_cost) is not None:
                    base = Decimal(raw_cost.replace(",", ""))
            for col, (header, value) in enumerate(zip(headers, values)):
                bbox = table.rows[row_index].cells[col]
                if not value or not bbox:
                    continue
                if header.startswith(("emd", "earnest money deposit")):
                    pct = re.fullmatch(r"(\d+(?:\.\d+)?)%\s*of estimated (?:amount|cost)", value, re.I)
                    if pct and base:
                        add(EMD, _percentage(base, pct[1]), value, bbox, f"{pct[1]}% × ₹{base:,}")
                    elif "₹" in header or "₹" in value or re.search(r"lakh|crore|lac", value, re.I):
                        add(EMD, parse_inr_amount(re.sub(r"/\s*-$", "", value)), value, bbox)
                elif header.startswith("average yearly turn over") and ("₹" in header or re.search(r"lakh|crore|lac", value, re.I)):
                    add(TURNOVER, parse_inr_amount(value), value, bbox)
                elif header.startswith(("last date", "closing date")) and "submission" in header and re.match(r"\d\d[./-]\d\d[./-]\d{4}", value):
                    add(DEADLINE, value, value, bbox)
            # A tax-exclusive base specified inline takes precedence over the table.
            if base and len(rows) == 2:
                pattern = (r"Average annual financial turn\s*over during last \d+ years[^.%]{0,80}?"
                           r"at least (\d+(?:\.\d+)?)% of estimated cost"
                           rf"(?:\s*\(Rs\.\s*({NUMBER}))?(?=\s*\(|\.)")
                for match in re.finditer(pattern, text, re.I):
                    cost = Decimal(match[2].replace(",", "")) if match[2] else base
                    add(TURNOVER, _percentage(cost, match[1]), match[0], calculation=f"{match[1]}% × ₹{cost:,}")


def _clean_meta_value(raw: str) -> str | None:
    """Clean extracted metadata text and reject masked, numeric, or placeholder tokens."""
    cleaned = _compact(raw).strip(" :;-–—")
    if not cleaned or re.fullmatch(r"[*\-_.]+", cleaned):
        return None
    if re.match(r"^\d+\.", cleaned):
        return None
    if cleaned.lower() in {"na", "n/a", "nil", "none", "not applicable", "null"}:
        return None
    if len(cleaned) < 2 or len(cleaned) > 220:
        return None
    return cleaned


def _extract_ge_metadata(raw_text: str, add) -> None:
    """Extract semantically distinct tender metadata from native/OCR page text."""
    if not raw_text:
        return
    # Line-aware patterns for GeM two-line label/value blocks and standard inline labels
    meta_patterns = [
        ("ministry", r"(?:Ministry/State Name|Ministry\s*[:\-])\s*(?:\n\s*)?([^\n]+)"),
        ("department", r"(?:Department Name|Department\s*[:\-])\s*(?:\n\s*)?([^\n]+)"),
        ("organization", r"(?:Organisation Name|Organization Name)\s*[:\-]?\s*(?:\n\s*)?([^\n]+)"),
        ("office_name", r"(?:Office Name)\s*[:\-]?\s*([^\n]+)"),
        ("buyer", r"(?:Buyer Name|Purchasing Office)\s*[:\-]?\s*(?:\n\s*)?([^\n]+)"),
        ("buyer", r"Beneficiary\s*:\s*(?:(?:CEO|Chief Executive Officer|Director)\s*(?:\n|,)?\s*)?([^,\n(]+)"),
        (
            "tender_description",
            r"(?:Item Category|Service Category|Bid Description)\s*[:\-]?\s*(?:\n\s*)?([^\n]+(?:\n(?!\s*(?:अनुबंध|Contract|Bid|Quantity|Ministry|Department|Organisation|Office|Beneficiary|[A-Za-z ]+/[A-Za-z ]+))[^\n]+){0,2})",
        ),
    ]
    seen_fields: set[str] = set()
    for key, pat in meta_patterns:
        if key in seen_fields:
            continue
        m = re.search(pat, raw_text, re.I)
        if not m:
            continue
        val = _clean_meta_value(m.group(1))
        if not val:
            continue
        # Avoid capturing another label as a value
        if re.match(r"^(?:Ministry|Department|Organisation|Office|Item Category|Bid )\b", val, re.I) and key == "buyer":
            continue
        seen_fields.add(key)
        add(key, val, _compact(m.group(0)))


def _read_page(page, text, ocr, raw_text=None):
    fields = []

    def add(key, value, quote, bbox=None, calculation=None):
        if value is None or (key == EMD and value <= 0):
            return
        if bbox is None:
            hits = page.search_for(quote)
            if not hits and key == "emd_required":
                hits = page.search_for(quote[quote.lower().rfind("required"):])
            if hits:
                rect = fitz.Rect(hits[0])
                for hit in hits[1:]:
                    rect |= hit
                if rect.height < page.rect.height * .25:
                    bbox = rect
        source = SourceCitation(page=page.number + 1, exact_text=quote, bbox=list(bbox) if bbox else None)
        field = FieldEvidence(field=key, value=value, source=source, ocr=ocr, calculation=calculation)
        if bbox:
            area = fitz.Rect(bbox) * page.rotation_matrix
            field.top = 100 * area.y0 / page.rect.height
            field.height = 100 * area.height / page.rect.height
        fields.append(field)

    for key, pattern, convert in RULES:
        for match in re.finditer(pattern, text, re.I):
            add(key, convert(match[1]), match[0])
    for key, value, quote in notice_fields(text):
        add(key, value, quote)
    _extract_ge_metadata(raw_text or text, add)
    for clause in re.finditer(r"bidder (?:should|shall|must) upload [^.]{1,240}", text, re.I):
        for match in re.finditer(r"PAN Card|GST Registration", clause[0], re.I):
            add("document", match[0], clause[0])
    if re.search(r"\bchecklist\b", text, re.I):
        for match in re.finditer(
            r"annual turnover of the bidder for last [a-z0-9]+ years|experience required for same/similar service for past [a-z0-9]+ years?|"
            r"MSE/Startup Certificate(?: \(if any\))?|PAN Card|GST Registration|"
            r"undertaking regarding compliance to (?:technical specifications|terms and conditions)|"
            r"undertaking that the firm has not been blacklisted|ITR for last [a-z0-9]+ years|registered local address proof of office",
            text, re.I,
        ):
            add("document", match[0], match[0])
    try:
        _table_fields(page, text, add)
    except (RuntimeError, ValueError, IndexError, TypeError):
        logger.warning("Could not read financial table on page %d", page.number + 1, exc_info=True)
    return fields


def reconcile_pdf(result, pages, file_path, *, schedule_pages=None):
    """Prefer explicit PDF rows. Withhold conflicting gates instead of choosing a lot."""
    if Path(file_path).suffix.lower() != ".pdf" or not Path(file_path).is_file():
        return result
    candidates = defaultdict(dict)
    try:
        pdf = fitz.open(str(file_path))
    except (fitz.FileDataError, fitz.EmptyFileError):
        logger.warning("Could not open PDF for independent row verification")
        return result
    previous = None
    with pdf as doc:
        for item in pages:
            page = doc[item["page"] - 1]
            raw_page_text = item.get("text") if item.get("is_ocr") else (page.get_text() or item.get("text") or "")
            if schedule_pages is not None and re.search(r"\bSchedule\s+\d", raw_page_text or "", re.I):
                schedule_pages.append({"page": item["page"], "text": raw_page_text, "is_ocr": item.get("is_ocr")})
            text = _compact(item.get("text")) if item.get("is_ocr") else ""
            text = text or _compact(raw_page_text) or _compact(item.get("text"))
            fields = _read_page(page, text, bool(item.get("is_ocr")), raw_text=raw_page_text)
            if previous and previous[0]+1 == item["page"]:
                header = re.search(r"EMD Details?(?:\s+\d+\s*/\s*\d+)?$", previous[1], re.I)
                flag = re.match(r"^(?:[^\d/]{1,35}/)?Required\s*:?\s*(Yes|No)\b", text, re.I)
                if header and flag:
                    fields.append(FieldEvidence(field="emd_required", value=flag[1].lower()=="yes",
                        source=SourceCitation(page=item["page"], exact_text=flag[0]),
                        calculation=f"EMD heading on page {previous[0]}: {header[0]}", ocr=bool(item.get("is_ocr"))))
            previous = item["page"], text
            if item.get("schedule_retry"):
                for key, value, quote in notice_fields(_compact(item["schedule_retry"])):
                    if key in {DEADLINE, "bid_opening_date", "pre_bid_meeting", "physical_submission_deadline"}:
                        fields.append(FieldEvidence(field=key, value=value, ocr=True,
                            source=SourceCitation(page=item["page"], exact_text=quote)))
            for field in fields:
                key = field.value.casefold() if field.field == "document" else field.value
                candidates[field.field].setdefault(key, field)

    conflicts = {key for key, values in candidates.items() if len(values) > 1 and key != "document"}
    if False in candidates.get("emd_required", {}) and EMD in candidates:
        conflicts.update((EMD, "emd_required"))
    if conflicts.intersection((EMD, "emd_required")):
        conflicts.update((EMD, "emd_required"))
    if not candidates:
        return result
    data = result.model_dump()
    for key, values in candidates.items():
        for field in values.values():
            field.conflict = key in conflicts
            data["evidence"].append(field.model_dump())
    if conflicts:
        data["review_notes"].append("Conflicting values found. Check the applicable lot or amendment before bidding.")
    for group, keys in GROUPS.items():
        section = data[group] or {}
        source = None
        for key in keys:
            if key in conflicts:
                section[key] = None
            elif key in candidates:
                field = next(iter(candidates[key].values()))
                section[key] = field.value
                # A performance guarantee cannot prove that an EMD was waived.
                if key != "epbg_percentage":
                    source = source or field.source.model_dump()
                if key == EMD:
                    section.update(emd_required=True, currency="INR")
                elif key == "emd_required" and field.value is False:
                    section[EMD] = None
        if group == "emd_and_exemptions" and EMD in conflicts:
            section["source"] = None
        elif source:
            section["source"] = source
        if section:
            data[group] = section
    return ExtractionResult.model_validate(data)


def quick_review(file_path):
    from .ingestion import ingest_document

    result = reconcile_pdf(ExtractionResult(), ingest_document(file_path), file_path)
    if not result.evidence:
        raise ValueError("No supported bid rows found. Try full AI analysis or check the PDF text and OCR setup.")
    return result.model_dump()
