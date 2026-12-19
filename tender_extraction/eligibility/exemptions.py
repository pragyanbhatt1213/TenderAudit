"""Clause-scoped MSME / Startup / conditional exemption extraction."""
from __future__ import annotations

import re
from typing import Any, Optional

_BENEFICIARIES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("mse", re.compile(r"(?i)\b(?:MSME|MSE|Micro\s+and\s+Small\s+Enterprise|Udyam|सूक्ष्म\s*(?:एवं\s*)?लघु\s*(?:उद्यम|उद्योग)|उद्यम\s*पंजीकरण)")),
    ("startup", re.compile(r"(?i)\bStartu?ps?\b|DPIIT\s+registered\s+Startup|स्टार्टअप")),
)

_AFFECTED: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("emd", re.compile(r"(?i)\bEMD\b|earnest\s+money\s+(?:deposit|security)|बयाना|धरोहर")),
    ("tender_fee", re.compile(r"(?i)tender\s+fee|bid\s+participation\s+fee|निविदा\s+शुल्क|आवेदन\s+हेतु\s+शुल्क")),
    ("turnover", re.compile(r"(?i)turnover|Bidder\s+Turnover|OEM\s+Average\s+Turnover|कारोबार|टर्न\s*ओवर")),
    ("experience", re.compile(r"(?i)experience(?:\s+criteria)?|Years\s+of\s+Past\s+Experience|अनुभव")),
    ("performance_security", re.compile(r"(?i)performance\s+(?:security|guarantee)|ePBG|निष्पादन\s+प्रतिभूति")),
    ("purchase_preference", re.compile(r"(?i)purchase\s+preference|खरीद\s+वरीयता|वरीयता")),
)

_ALLOW = re.compile(
    r"(?i)exempt(?:ed|ion)?|relax(?:ed|ation|e[sd]?)?|छूट(?:\s+दी\s+जाएगी|\s+है|\s+देय)?|रियायत|माफ़",
)
_DENY = re.compile(
    r"(?i)no\s+(?:exemption|relaxation)|not\s+exempt|not\s+eligible|no\s+\w+\s+relaxation|not\s+be\s+(?:provided|eligible|relaxed|exempted)"
    r"|not\s+eligible\s+for\s+the\s+exemption|shall\s+not\s+be\s+(?:exempt|relaxed)"
    r"|छूट\s+(?:प्रदान\s+)?नहीं|छूट\s+देय\s+नहीं|छूट\s+नहीं\s+दी\s+जाएगी|माफ़\s+नहीं",
)
_CONDITIONAL = re.compile(
    r"(?i)subject\s+to|provided\s+that|on\s+submission\s+of|must\s+(?:be\s+)?submit"
    r"|valid\s+Udyam|certificate\s+to\s+prove|की\s+दशा\s+में|के\s+अधीन|पंजीकरण|पजीकरण",
)
_TRADER_EXCLUSION = re.compile(
    r"(?i)traders?\s+are\s+(?:excluded|not eligible)|resellers?\s+offering[^.]{0,80}not\s+eligible",
)
_PROOF = re.compile(
    r"(?i)(valid\s+Udyam[^.,;\n]{0,40}certificate|Udyam\s+registration[^.,;\n]{0,30}"
    r"|DPIIT\s+registration[^.,;\n]{0,30}|supporting\s+documents?[^.,;\n]{0,60})",
)

_GEM_RELAXATION_LABEL = re.compile(
    r"(?i)(?P<beneficiary>MSE|Startup)\s+Relaxation\s+for\s+"
    r"(?P<scope>(?:Years\s+of\s+)?Experience(?:\s+and\s+Turnover)?|Turn\s*over)"
)

_PARTIAL_EXPERIENCE = re.compile(
    r"(?i)\bExperience\s*[-:]\s*(\d+(?:\.\d+)?)\s*years?(?:\s*\(s\))?"
)
_PARTIAL_TURNOVER = re.compile(
    r"(?i)\bTurn\s*over\s+value\s*[-:]\s*([\d,.]+)\s*"
    r"\(\s*in\s+(lakhs?|crores?)\s*\)"
)
_STANDARD_EMD_EXEMPTION = re.compile(
    r"(?P<quote>(?:EMD\s+EXEMPTION\s*:\s*)?The\s+bidder\s+seeking\s+EMD\s+exemption\b"
    r"[\s\S]{0,500}?Under\s+MSE\s+category\b[\s\S]{0,350}?"
    r"Traders\s+are\s+excluded[^.\n]*(?:\.)?)",
    re.I,
)

_STATUS_ORDER = {"allowed": 0, "conditional": 1, "not_allowed": 2, "not_stated": 3}


def _status_for(text: str) -> str:
    if _DENY.search(text):
        return "not_allowed"
    if _ALLOW.search(text):
        return "conditional" if _CONDITIONAL.search(text) else "allowed"
    return "not_stated"


def _affected_for(text: str) -> list[str]:
    hits: list[str] = []
    for key, pattern in _AFFECTED:
        if pattern.search(text):
            hits.append(key)
    return hits


def _beneficiaries_for(text: str) -> list[str]:
    found: list[str] = []
    for key, pattern in _BENEFICIARIES:
        if pattern.search(text):
            found.append(key)
    return found


def extract_exemptions(clauses, *, document_id, full_text_by_page=None):
    entries = []

    def add(page, quote, who, scope, status, kind, proof=None, excluded=False):
        entries.append(dict(
            beneficiary=who, requirements=scope, status=status, kind=kind,
            required_proof=proof, conditions=[quote] if status == "conditional" else [],
            exclusions=["traders"] if excluded else [],
            source=dict(document_id=document_id, page=page, exact_text=quote),
            verification_status="source_verified"))

    from .financial import amount_exact

    standard_emd_pages: set[int] = set()
    for page, raw in (full_text_by_page or {}).items():
        for match in _STANDARD_EMD_EXEMPTION.finditer(raw):
            quote = match["quote"].strip()
            proof = _PROOF.search(quote)
            complete = bool(
                proof
                and re.search(r"manufacturers?\s+for\s+goods", quote, re.I)
                and re.search(r"service\s+providers?\s+for\s+services", quote, re.I)
                and _TRADER_EXCLUSION.search(quote)
            )
            add(
                page,
                quote,
                "mse",
                ["emd"],
                "conditional" if complete else "ambiguous",
                "clause",
                proof[1].strip() if proof else None,
                bool(_TRADER_EXCLUSION.search(quote)),
            )
            if complete:
                standard_emd_pages.add(page)

    for page, raw in (full_text_by_page or {}).items():
        labels = list(_GEM_RELAXATION_LABEL.finditer(raw))
        for index, label in enumerate(labels):
            next_label = labels[index + 1].start() if index + 1 < len(labels) else len(raw)
            value_start = label.end()
            value_end = min(next_label, value_start + 220)
            value_match = re.search(r"\b(Yes|No)\b", raw[value_start:value_end], re.I)
            if not value_match:
                continue
            status_text = value_match[1].lower()
            detail_start = value_start + value_match.end()
            detail_text = raw[detail_start:value_end]
            scopes_text = label["scope"].casefold()
            requirements = []
            if "experience" in scopes_text:
                requirements.append("experience")
            if "turnover" in scopes_text:
                requirements.append("turnover")
            partial = status_text == "yes" and bool(re.search(r"\bPartial\b", detail_text, re.I))
            reduced_experience = _PARTIAL_EXPERIENCE.search(detail_text) if partial else None
            reduced_turnover = _PARTIAL_TURNOVER.search(detail_text) if partial else None
            used_ends = [value_start + value_match.end()]
            if reduced_experience:
                used_ends.append(detail_start + reduced_experience.end())
            if reduced_turnover:
                used_ends.append(detail_start + reduced_turnover.end())
            quote = raw[label.start():max(used_ends)].strip()
            status = (
                "not_allowed" if status_text == "no"
                else "conditional" if partial
                else "allowed"
            )
            add(page, quote, label["beneficiary"].lower(), requirements, status, "table")
            if partial:
                entry = entries[-1]
                entry["relaxation"] = "partial"
                if reduced_experience:
                    entry["reduced_experience_years"] = reduced_experience[1]
                if reduced_turnover:
                    entry["reduced_turnover_inr"] = amount_exact(
                        f"{reduced_turnover[1]} {reduced_turnover[2]}"
                    )
                if (
                    ("experience" in requirements and not reduced_experience)
                    or ("turnover" in requirements and not reduced_turnover)
                ):
                    entry["verification_status"] = "review_required"

    for c in clauses:
        for sentence in re.split(r"(?<=[।;])\s*|(?<!Rs)\.\s+|\s+but\s+", c["text"]):
            sentence = sentence.strip()
            if not sentence or _GEM_RELAXATION_LABEL.search(sentence):
                continue
            who = _beneficiaries_for(sentence)
            scopes = _affected_for(sentence)
            if (
                c["page"] in standard_emd_pages
                and "mse" in who
                and "emd" in scopes
                and re.search(r"under\s+MSE\s+category|traders?\s+are\s+excluded", sentence, re.I)
            ):
                continue
            if not who and scopes and _DENY.search(sentence):
                who = ["unspecified"]
            if not scopes or not who:
                if _TRADER_EXCLUSION.search(sentence) and entries and entries[-1]["source"]["page"] == c["page"]:
                    entries[-1].update(exclusions=["traders"], exclusion_source=sentence)
                continue
            if "purchase_preference" in scopes and not re.search(r"applicable|allowed|eligible|entitled|वरीयता|प्रदान", sentence, re.I):
                scopes.remove("purchase_preference")
                if not scopes:
                    continue
            if "purchase_preference" in scopes:
                if len(scopes) != 1:
                    scopes.remove("purchase_preference")
                    status = _status_for(sentence)
                else:
                    status = "not_allowed" if re.search(r"not applicable|\bno\b", sentence, re.I) else "allowed"
            else:
                status = _status_for(sentence)
            if status == "not_stated":
                continue
            proof = _PROOF.search(sentence)
            for beneficiary in who:
                add(c["page"], sentence, beneficiary, scopes, status, "clause",
                    proof[1] if proof else None, bool(_TRADER_EXCLUSION.search(sentence)))
    for entry in entries:
        if entry["kind"] != "table" or entry["status"] != "allowed":
            continue
        # A table Yes establishes permission, not unconditional entitlement.
        detail = [r for r in entries if r["kind"] == "clause"
                  and r["beneficiary"] == entry["beneficiary"] and r["status"] == "conditional"
                  and set(r["requirements"]).intersection(entry["requirements"])]
        if detail:
            entry.update(status="conditional", conditions=[r["source"]["exact_text"] for r in detail],
                         sources=[entry["source"], *(r["source"] for r in detail)])
    return entries


def exemption_status(entries, beneficiary, requirement):
    statuses = {e["status"] for e in entries if e["beneficiary"] == beneficiary
                and requirement in e["requirements"]}
    matching = [e for e in entries if e["beneficiary"] == beneficiary
                and requirement in e["requirements"]]
    if "conflict" in statuses or (
        "not_allowed" in statuses
        and statuses.intersection({"allowed", "conditional"})
    ):
        return "conflict"
    if "ambiguous" in statuses:
        return "ambiguous"
    if any(e.get("verification_status") == "review_required" for e in matching):
        return "ambiguous"
    if statuses == {"not_allowed"}:
        return "not_allowed"
    if statuses == {"not_stated"}:
        return "not_stated"
    if "conditional" in statuses:
        return "conditional"
    if statuses == {"allowed"}:
        return "allowed"
    return "not_stated"
