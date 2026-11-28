from __future__ import annotations

import json

import pytest

from tender_extraction import extraction
from tender_extraction.normalization import (
    normalize_indian_state,
    parse_inr_amount,
)
from tender_extraction.schemas import (
    EMDAndExemptions,
    EligibilityCriteria,
    ProcurementExtraction,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("₹1,66,000", 166000),
        ("रू0 1,05,30,000", 10530000),
        ("बयाना राशि EMD Amount: रू0 1,66,000", 166000),
        ("Rs. 45,000/-", 45000),
        ("1.05 Cr", 10500000),
        ("16.6 Lakh", 1660000),
        ("54.68 LAKH", 5468000),
        ("41.007 CRORE", 410070000),
        ("1.5 Crore", 15000000),
        ("2.25 Lakh", 225000),
        ("INR 2 crore", 20000000),
        ("2.5 Crores", 25000000),
        ("3.25 lac", 325000),
        ("₹0", 0),
        ("0", 0),
        ("45,000", 45000),
        ("1,23,45,678", 12345678),
        ("1,234,567", 1234567),
        ("₹1.50 Cr", 15000000),
        ("₹१६६०००", 166000),
        ("एक करोड़ पांच लाख तीस हजार", 10530000),
        ("एक लाख छियासठ हजार", 166000),
        ("दो लाख ग्यारह हजार", 211000),
        ("पच्चीस हजार", 25000),
        ("एक सौ पचास", 150),
        ("दो करोड़", 20000000),
        ("रुपये एक करोड़ पांच लाख तीस हजार मात्र", 10530000),
        ("न्यूनतम टर्नओवर एक करोड़ पांच लाख तीस हजार रुपये", 10530000),
        ("पाँच लाख", 500000),
        ("छियासठ हजार", 66000),
        ("निन्यानवे", 99),
        ("one lakh sixty-six thousand", 166000),
        ("one hundred and twenty five thousand", 125000),
        ("two crore five lakh", 20500000),
        (166000, 166000),
        (0.0, 0),
    ],
)
def test_parse_inr_amount_valid_cases(raw, expected):
    assert parse_inr_amount(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "",
        "NOT_FOUND",
        "12,34,5",
        "-500",
        "abc",
        "₹",
        "1.2 billion",
        "12-05-2026",
        float("nan"),
        float("inf"),
        True,
    ],
)
def test_parse_inr_amount_rejects_malformed_or_missing_values(raw):
    assert parse_inr_amount(raw) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Gadhwal", "Uttarakhand"),
        ("Tehri Garhwal", "Uttarakhand"),
        ("Bhagirathi Bhawan; Bhagirathi", "Uttarakhand"),
        ("Dehradun", "Uttarakhand"),
        ("Udham Singh Nagar", "Uttarakhand"),
        ("Baghpat", "Uttar Pradesh"),
        ("Noida", "Uttar Pradesh"),
        ("Kanpur", "Uttar Pradesh"),
        ("not a state", None),
        ("Jaisalmer", "Rajasthan"),
        ("Ahmedabad", "Gujarat"),
        ("Bengaluru", "Karnataka"),
        ("New Delhi", "Delhi"),
        ("NOT_FOUND", None),
        ("not specifically mentioned", None),
        (None, None),
    ],
)
def test_normalize_indian_state(raw, expected):
    assert normalize_indian_state(raw) == expected


def test_procurement_amounts_are_normalized_without_changing_citations():
    payload = {
        "emd_and_exemptions": {
            "emd_amount": "रू0 1,66,000",
            "source": {"exact_text": "बयाना राशि रू0 1,66,000"},
        },
        "eligibility_criteria": {
            "turnover_threshold": "एक करोड़ पांच लाख तीस हजार",
            "source": {"exact_text": "न्यूनतम टर्नओवर एक करोड़ पांच लाख तीस हजार"},
        },
    }

    normalized = extraction._normalize_procurement_amounts(payload)

    assert normalized["emd_and_exemptions"]["emd_amount"] == 166000
    assert normalized["eligibility_criteria"]["min_avg_annual_turnover"] == 10530000
    assert "turnover_threshold" not in normalized["eligibility_criteria"]
    assert normalized["emd_and_exemptions"]["source"]["exact_text"] == (
        "बयाना राशि रू0 1,66,000"
    )
    assert normalized["eligibility_criteria"]["source"]["exact_text"] == (
        "न्यूनतम टर्नओवर एक करोड़ पांच लाख तीस हजार"
    )


def test_unparseable_optional_amounts_become_null_without_touching_source():
    payload = {
        "emd_and_exemptions": {
            "emd_amount": "NOT_FOUND",
            "source": {"exact_text": "EMD amount is not stated"},
        },
        "eligibility_criteria": {
            "min_avg_annual_turnover": "not disclosed",
            "source": {"exact_text": "Turnover requirement not disclosed"},
        },
    }

    normalized = extraction._normalize_procurement_amounts(payload)

    assert normalized["emd_and_exemptions"]["emd_amount"] is None
    assert normalized["eligibility_criteria"]["min_avg_annual_turnover"] is None
    assert normalized["emd_and_exemptions"]["source"]["exact_text"] == (
        "EMD amount is not stated"
    )


def test_procurement_extraction_normalizes_amounts_before_schema_validation(monkeypatch):
    payload = ProcurementExtraction().model_dump()
    payload["emd_and_exemptions"] = EMDAndExemptions().model_dump()
    payload["eligibility_criteria"] = EligibilityCriteria().model_dump()
    payload["emd_and_exemptions"]["emd_amount"] = "रू0 1,66,000"
    payload["emd_and_exemptions"]["source"] = {
        "chunk_id": "emd",
        "page": 2,
        "clause": "EMD",
        "exact_text": "बयाना राशि रू0 1,66,000",
        "bbox": None,
    }
    payload["eligibility_criteria"]["min_avg_annual_turnover"] = (
        "एक करोड़ पांच लाख तीस हजार"
    )
    payload["eligibility_criteria"]["source"] = {
        "chunk_id": "turnover",
        "page": 3,
        "clause": "Eligibility",
        "exact_text": "न्यूनतम टर्नओवर एक करोड़ पांच लाख तीस हजार",
        "bbox": None,
    }

    monkeypatch.setattr(extraction, "load_model", lambda: object())
    monkeypatch.setattr(extraction, "_build_bounded_prompt", lambda *_: "prompt")
    monkeypatch.setattr(extraction, "_get_json_grammar", lambda *_: None)
    monkeypatch.setattr(
        extraction,
        "_call_llm",
        lambda *_args, **_kwargs: json.dumps(payload, ensure_ascii=False),
    )

    result = extraction.extract_procurement_details([{"chunk": {}}])

    assert result["emd_and_exemptions"]["emd_amount"] == 166000.0
    assert result["eligibility_criteria"]["min_avg_annual_turnover"] == 10530000.0
    assert result["emd_and_exemptions"]["source"]["exact_text"] == (
        "बयाना राशि रू0 1,66,000"
    )
    assert result["eligibility_criteria"]["source"]["exact_text"] == (
        "न्यूनतम टर्नओवर एक करोड़ पांच लाख तीस हजार"
    )
