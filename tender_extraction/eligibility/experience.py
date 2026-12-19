"""Similar-work experience intelligence (OR/AND alternatives) in EN and HI."""
from __future__ import annotations

import re
from typing import Any, Optional

from .conditions import build_requirement
from .financial import amount_disagreements, to_inr

_COUNT_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पांच": 5,
}
_COUNT_ALT = r"(one|two|three|four|five|एक|दो|तीन|चार|पांच|\d+)"

_START = re.compile(
    rf"(?<!\w){_COUNT_ALT}\s+(?:(?:similar|completed|successfully completed)\s+){{1,3}}"
    r"(?:works?|services?|contracts?|assignments?|projects?)\b"
    rf"|(?<!\w){_COUNT_ALT}\s+(?:अलग[- ]अलग\s+)?(?:समान\s+)?(?:कार्य|सेवाएं)", re.I)
_JOIN = re.compile(r"\b(or|and)\b|(?<!\S)(या|अथवा|एवं|तथा)(?!\S)", re.I)
_YEARS = re.compile(rf"(?:last|past|previous|विगत|पिछले|गत)\s+{_COUNT_ALT}\s+(?:financial\s+)?(?:years?|वर्ष)", re.I)
_CURRENT = re.compile(r"current\s+financial\s+year\s+(?:and|plus|&)\s+(?:the\s+)?$", re.I)
_VALUE = re.compile(
    r"(?P<currency>₹|Rs\.?|INR|रु[0०.]?|रू[0०.]?|Go|wo)?\s*(?P<n>\d[\d,]*(?:\.\d+)?)"
    r"(?:[-–](?P=n))?\s*(?P<unit>%|percent|प्रतिशत|lakhs?|lacs?|crores?|लाख|करोड़)?", re.I)
_EST = re.compile(r"estimated\s+(?:cost|(?:bid |contract )?value)|अनुमानित लागत", re.I)
_PAST_PERFORMANCE = re.compile(r"\bPast\s+Performance\s*:", re.I)
_SECTION_BOUNDARY = re.compile(
    r"(?im)^[ \t]*(?:(?:\d{1,2}(?:\.\d+)*[.)])\s*)?"
    r"(?:scope(?:\s+of\s+work)?|technical\s+(?:specifications?|qualification)|"
    r"eligibility\s+criteria|financial\s+(?:criteria|eligibility)|turnover|"
    r"emd(?:\s+details?)?|delivery\s+(?:schedule|terms?)|payment\s+terms?|"
    r"documents?\s+required|terms\s+and\s+conditions|schedule\s+of\s+requirements)"
    r"\b[^\n]{0,120}$"
)
_PERFORMANCE_PERCENT = re.compile(
    r"(?P<percentage>\d+(?:\.\d+)?)\s*%\s*of\s+(?:the\s+)?bid\s+quantity",
    re.I,
)
_PERFORMANCE_LOOKBACK = re.compile(
    rf"\bone\s+of\s+(?:the\s+)?(?:last|previous|past)\s+"
    rf"(?P<years>{_COUNT_ALT})\s+(?:financial\s+)?years?\b",
    re.I,
)
_PARAGRAPH_BOUNDARY = re.compile(r"\n[ \t]*\n")


def _count(word):
    return int(word) if word.isdigit() else _COUNT_WORDS.get(word.lower())


def _alternative(start, body, estimated):
    count = _count(start[1] or start[2])
    if not count or count > 100:
        return
    for m in _VALUE.finditer(body):
        unit = (m["unit"] or "").lower()
        if not unit and not m["currency"]:
            continue
        if unit in {"%", "percent", "प्रतिशत"}:
            if not estimated:
                return
            return dict(minimum_contracts=count, minimum_value_pct=m["n"], value_basis="estimated_cost")
        value = to_inr(m["n"].rstrip(",") + " " + unit)
        if not value:
            return
        aggregate = bool(re.search(r"aggregate|cumulative|combined|कुल", body, re.I))
        if count > 1 and not aggregate and not re.search(r"each|प्रत्येक|अलग|(\d+)[-–]\1", start[0]+body, re.I):
            return
        key = "minimum_total_inr" if aggregate else "minimum_value_each_inr"
        return {"minimum_contracts": count, key: value, "aggregate": aggregate}


def extract_similar_work_requirements(clauses, *, document_id, full_text_by_page=None):
    """Group adjacent alternatives only when the source explicitly connects them."""
    requirements, notes = [], []
    pages = full_text_by_page or {}
    parts, spans, offset = [], [], 0
    for page, raw in pages.items():
        spans.append((page, offset, offset+len(raw)))
        parts.append(raw)
        offset += len(raw)+1
    text = "\n".join(parts)
    starts = list(_START.finditer(text))
    i = 0
    while i < len(starts):
        first = starts[i].start()
        prefix = text[max(0, first-350):first]
        windows = list(_YEARS.finditer(prefix))
        if windows and not re.search(r"[।;]|\.\s+[A-Z]", prefix[windows[-1].end():]):
            start = windows[-1].start()
            current = _CURRENT.search(prefix[:start])
            first -= len(prefix) - (current.start() if current else start)
        chunks, joins = [], []
        while i < len(starts):
            m = starts[i]
            i += 1
            stop = min(m.end()+230, starts[i].start() if i < len(starts) else len(text))
            body = text[m.end():stop]
            boundary = re.search(r"।|\.(?=\s|$)(?<!Rs\.)|\n\s*\n", body)
            connectors = list(_JOIN.finditer(body))
            linked = (i < len(starts) and stop == starts[i].start() and connectors
                      and len(body)-connectors[-1].end() < 36
                      and not re.search(r"[A-Za-zऀ-ॿ]", _YEARS.sub("", body[connectors[-1].end():]).replace("ों में", ""))
                      and (not boundary or boundary.start() > connectors[-1].start()))
            if not linked and boundary:
                body = body[:boundary.start()]
            chunks.append((m, body))
            if not linked:
                break
            joins.append("OR" if connectors[-1][0].lower() in {"or", "या", "अथवा"} else "AND")
        end = m.end()+len(body)
        quote = text[first:end].strip()
        # Never turn a disagreement into an effective financial threshold.
        # The page-level extractor retains the mismatch in the review notes.
        if any(amount_disagreements(quote)):
            continue
        alts = [_alternative(a, b, _EST.search(quote)) for a, b in chunks]
        if len(alts) == 1 and re.search(r"\bOR\b|\sया\s|अथवा", body, re.I):
            notes.append("Verify an incomplete alternative in the similar-work clause.")
            continue
        if not all(alts) or len(set(joins)) > 1:
            if any(alts) or _VALUE.search(quote):
                notes.append("Verify an ambiguous similar-work threshold in the original clause.")
            continue
        sources = [{"document_id": document_id, "page": p,
                    "exact_text": text[max(start, first):min(stop, end)].strip()}
                   for p, start, stop in spans if start < end and stop > first]
        years = _YEARS.search(quote)
        row = build_requirement(category="similar_work", document_id=document_id,
            page=sources[0]["page"], exact_text=sources[0]["exact_text"], index=len(requirements)+1,
            operator=joins[0] if joins else "SINGLE", alternatives=alts,
            lookback_years=_count(years[1]) if years else None)
        if years and _CURRENT.search(quote[:years.start()]) and "financial" in years[0].lower():
            row["time_scope"] = f"current FY and last {years[1].lower()} financial years"
            row["includes_current_fy"] = True
        row["sources"] = sources
        requirements.append(row)
    return requirements, notes


def extract_past_performance_requirements(pages, *, document_id):
    """Extract complete, page-cited GeM past-performance clauses."""
    requirements = []
    parts = []
    page_spans = []
    offset = 0
    for item in pages:
        try:
            page = int(item.get("page") or 1)
        except (TypeError, ValueError):
            continue
        raw_text = item.get("text") or item.get("raw_text") or ""
        text = raw_text.strip("\r\n")
        page_spans.append((page, offset, offset + len(text)))
        parts.append(text)
        offset += len(text) + 1
    full_text = "\n".join(parts)

    for heading in _PAST_PERFORMANCE.finditer(full_text):
        quote_start = heading.start()
        line_start = full_text.rfind("\n", 0, quote_start) + 1
        prefix = full_text[line_start:quote_start]
        if re.fullmatch(r"\s*\(?\d{1,2}[.)]\s*", prefix):
            quote_start = line_start

        end = min(len(full_text), quote_start + 1800)
        boundaries = [
            match.start()
            for pattern in (_PARAGRAPH_BOUNDARY, _SECTION_BOUNDARY)
            if (match := pattern.search(full_text, heading.end(), end))
        ]
        next_heading = _PAST_PERFORMANCE.search(full_text, heading.end(), end)
        if next_heading:
            boundaries.append(next_heading.start())
        if boundaries:
            end = min(end, *boundaries)

        quote = full_text[quote_start:end].strip()
        percentage = _PERFORMANCE_PERCENT.search(quote)
        lookback = _PERFORMANCE_LOOKBACK.search(quote)
        years = _count(lookback["years"]) if lookback else None
        has_bidder_and_oem = bool(
            re.search(r"\bbidder\b", quote, re.I)
            and re.search(r"\bOEM\b", quote, re.I)
        )
        has_similar_products = bool(
            re.search(r"same\s+or\s+similar\s+(?:category\s+)?products?", quote, re.I)
        )
        has_public_buyers = bool(
            re.search(r"central\s*/\s*state\s+govt", quote, re.I)
            and re.search(r"\bPSU\b", quote, re.I)
        )
        has_cumulative_contracts = bool(
            re.search(r"relevant\s+contracts?", quote, re.I)
            and re.search(r"cumulative.{0,100}one\s+financial\s+year", quote, re.I | re.S)
        )
        if percentage and lookback and has_public_buyers and has_cumulative_contracts:
            relevant_ends = [
                percentage.end(),
                lookback.end(),
                max(
                    match.end()
                    for match in re.finditer(
                        r"central\s*/\s*state\s+govt|PSU|"
                        r"cumulative.{0,100}one\s+financial\s+year",
                        quote,
                        re.I | re.S,
                    )
                ),
            ]
            relevant_end = max(relevant_ends)
            sentence_end = re.search(r"[.!?।](?:\s|$)", quote[relevant_end:])
            if sentence_end:
                end = min(end, quote_start + relevant_end + sentence_end.end())
                quote = full_text[quote_start:end].strip()
                percentage = _PERFORMANCE_PERCENT.search(quote)
                lookback = _PERFORMANCE_LOOKBACK.search(quote)

        sources = []
        for source_page, source_start, source_end in page_spans:
            overlap_start = max(source_start, quote_start)
            overlap_end = min(source_end, end)
            if overlap_start >= overlap_end:
                continue
            exact_text = full_text[overlap_start:overlap_end].strip()
            if exact_text:
                sources.append({
                    "document_id": document_id,
                    "page": source_page,
                    "exact_text": exact_text,
                })
        if not sources:
            continue

        row = build_requirement(
            category="past_performance",
            document_id=document_id,
            page=sources[0]["page"],
            exact_text=sources[0]["exact_text"],
            index=len(requirements) + 1,
            operator="SINGLE",
            subject="bidder_or_oem" if has_bidder_and_oem else "bidder",
            applicability="mandatory",
            lookback_years=years,
            verification_status=(
                "source_verified"
                if percentage and years and has_bidder_and_oem and has_similar_products
                and has_public_buyers and has_cumulative_contracts
                else "review_required"
            ),
        )
        row["sources"] = sources
        supplier_text = " ".join(
            norm_source
            for norm_source in (
                re.sub(r"\s+", " ", quote).strip(),
            )
        )
        supplier_relationship = "UNKNOWN"
        if re.search(r"\b(?:both)\b.{0,40}\bbidder\b.{0,40}\band\b.{0,40}\boem\b", supplier_text, re.I):
            supplier_relationship = "AND"
        elif re.search(r"\bbidder\b.{0,40}\band\b.{0,40}\boem\b", supplier_text, re.I):
            supplier_relationship = "AND"
        elif re.search(r"\b(?:either|the)\b.{0,40}\bbidder\b.{0,40}\bor\b.{0,40}\boem\b", supplier_text, re.I):
            supplier_relationship = "OR"
        elif re.search(r"\bbidder\b.{0,40}\bor\b.{0,40}\boem\b", supplier_text, re.I):
            supplier_relationship = "OR"
        row.update(
            condition_text=quote,
            supplier_relationship=supplier_relationship,
            percentage_of_bid_quantity=percentage["percentage"] if percentage else None,
            minimum_qualifying_years=1 if lookback else None,
            lookback_basis="financial_years" if lookback else None,
            product_scope="same_or_similar" if has_similar_products else None,
            qualifying_buyers=(
                ["central_government", "state_government", "psu"]
                if has_public_buyers else []
            ),
            supply_basis=(
                "cumulative_order_quantity_in_any_one_financial_year"
                if has_cumulative_contracts else None
            ),
            evidence_required="relevant_contracts" if has_cumulative_contracts else None,
        )
        requirements.append(row)
    return requirements
