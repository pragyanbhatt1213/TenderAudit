from __future__ import annotations

import pytest

from tender_extraction.schemas import EMDAndExemptions, ExtractionResult
from tender_extraction.scoring import evaluate_hard_gates, score_tender_match


def _profile(**overrides):
    profile = {
        "company_name": "Configurable bidder",
        "currency": "INR",
        "avg_annual_turnover_3yr": 100,
        "years_of_experience": 5,
        "is_mse_registered": False,
        "is_startup_registered": False,
        "max_emd_capacity": 500,
        "operating_states": ["Uttarakhand"],
        "certifications": [],
        "exclusions": [],
    }
    profile.update(overrides)
    return profile


def _tender(**overrides):
    result = {
        "scope_of_work": {"summary": "General supply"},
        "eligibility_criteria": {
            "min_avg_annual_turnover": 100,
            "min_experience_years": 3,
            "mse_turnover_relaxation": False,
            "mse_experience_relaxation": False,
            "required_certifications": [],
        },
        "emd_and_exemptions": {
            "emd_required": False,
            "emd_amount": None,
            "currency": "INR",
            "mse_exemption_allowed": False,
            "startup_exemption_allowed": False,
        },
        "delivery_locations": [{"state": "Uttarakhand"}],
        "boq_items": [],
    }
    result.update(overrides)
    return result


def _gate(evaluation, name):
    return next(gate for gate in evaluation["gate_results"] if gate["gate"] == name)


def test_turnover_exact_threshold_is_a_pass():
    evaluation = evaluate_hard_gates(_profile(), _tender())

    assert _gate(evaluation, "Turnover")["status"] == "PASS"
    assert ">= required 100" in _gate(evaluation, "Turnover")["reason"]


@pytest.mark.parametrize(
    ("turnover", "expected_status"),
    [(50, "PASS"), (49.99, "FAIL")],
)
def test_mse_relaxation_requires_at_least_half_the_turnover(
    turnover,
    expected_status,
):
    profile = _profile(avg_annual_turnover_3yr=turnover, is_mse_registered=True)
    tender = _tender(eligibility_criteria={
        "min_avg_annual_turnover": 100,
        "min_experience_years": 3,
        "mse_turnover_relaxation": True,
        "mse_experience_relaxation": False,
        "required_certifications": [],
    })

    gate = _gate(evaluate_hard_gates(profile, tender), "Turnover")

    assert gate["status"] == expected_status
    assert "50%" in gate["reason"]


@pytest.mark.parametrize(
    ("is_mse", "relaxation"),
    [(False, True), (True, False)],
)
def test_turnover_relaxation_requires_both_mse_status_and_tender_clause(
    is_mse,
    relaxation,
):
    profile = _profile(avg_annual_turnover_3yr=50, is_mse_registered=is_mse)
    tender = _tender(eligibility_criteria={
        "min_avg_annual_turnover": 100,
        "min_experience_years": 3,
        "mse_turnover_relaxation": relaxation,
        "mse_experience_relaxation": False,
        "required_certifications": [],
    })

    assert _gate(evaluate_hard_gates(profile, tender), "Turnover")["status"] == "FAIL"


@pytest.mark.parametrize(
    ("experience", "expected_status"),
    [(3, "PASS"), (2, "FAIL")],
)
def test_experience_gate_boundary(experience, expected_status):
    profile = _profile(years_of_experience=experience)

    gate = _gate(evaluate_hard_gates(profile, _tender()), "Experience")

    assert gate["status"] == expected_status


@pytest.mark.parametrize(
    ("profile_changes", "emd_changes"),
    [
        ({"is_mse_registered": True}, {"mse_exemption_allowed": True}),
        ({"is_startup_registered": True}, {"startup_exemption_allowed": True}),
    ],
)
def test_emd_exemption_overrides_capacity_gate(profile_changes, emd_changes):
    profile = _profile(max_emd_capacity=10, **profile_changes)
    tender = _tender(emd_and_exemptions={
        "emd_required": True,
        "emd_amount": 200,
        "currency": "INR",
        "mse_exemption_allowed": False,
        "startup_exemption_allowed": False,
        **emd_changes,
    })

    gate = _gate(evaluate_hard_gates(profile, tender), "EMD Capacity")

    assert gate["status"] == "PASS"
    assert "exemption applies" in gate["reason"]


def test_emd_without_exemption_fails_when_capacity_is_short():
    tender = _tender(emd_and_exemptions={
        "emd_required": True,
        "emd_amount": 200,
        "currency": "INR",
        "mse_exemption_allowed": False,
        "startup_exemption_allowed": False,
    })

    assert _gate(
        evaluate_hard_gates(_profile(max_emd_capacity=199), tender),
        "EMD Capacity",
    )["status"] == "FAIL"


def test_emd_missing_amount_and_currency_mismatch_are_conditional():
    missing = _tender(emd_and_exemptions={
        "emd_required": True,
        "emd_amount": None,
        "currency": "INR",
    })
    mismatch = _tender(emd_and_exemptions={
        "emd_required": True,
        "emd_amount": 10,
        "currency": "USD",
    })

    assert _gate(evaluate_hard_gates(_profile(), missing), "EMD Capacity")["status"] == "CONDITIONAL"
    assert _gate(evaluate_hard_gates(_profile(), mismatch), "EMD Capacity")["status"] == "CONDITIONAL"


def test_conflicting_emd_amount_and_requirement_need_review():
    tender = _tender(emd_and_exemptions={
        "emd_required": False,
        "emd_amount": 10000,
        "currency": "INR",
    })

    assert _gate(evaluate_hard_gates(_profile(max_emd_capacity=0), tender), "EMD Capacity")["status"] == "CONDITIONAL"


def test_empty_extraction_withholds_match_score(monkeypatch):
    def unexpected_scoring(*args):
        pytest.fail("Incomplete eligibility should not invoke the strategic model")

    monkeypatch.setattr("tender_extraction.scoring._run_llm_scoring", unexpected_scoring)
    score = score_tender_match(_profile(), ExtractionResult())
    assert score["eligibility_status"] == "CONDITIONAL"
    assert score["hard_gates_passed"] is False
    assert score["match_score"] is None
    assert all(gate["status"] == "CONDITIONAL" for gate in score["gate_results"])


@pytest.mark.parametrize(("emd", "status"), [
    (EMDAndExemptions().model_dump(), "CONDITIONAL"),
    ({"emd_required": False}, "CONDITIONAL"),  # older results defaulted to false
    ({"emd_required": False, "source": {"exact_text": "EMD is not required."}}, "PASS"),
])
def test_unstated_and_explicit_no_deposit_terms(emd, status):
    result = evaluate_hard_gates(_profile(), _tender(emd_and_exemptions=emd))
    assert _gate(result, "EMD Capacity")["status"] == status


def test_missing_capacity_is_distinct_from_zero():
    tender = _tender(emd_and_exemptions={"emd_required": True, "emd_amount": 20})
    assert _gate(evaluate_hard_gates(_profile(max_emd_capacity=None), tender), "EMD Capacity")["status"] == "CONDITIONAL"
    assert evaluate_hard_gates(_profile(max_emd_capacity=0), tender)["eligibility_status"] == "DISQUALIFIED"


@pytest.mark.parametrize(
    ("operating_states", "expected_status"),
    [(["Uttarakhand"], "PASS"), (["Haryana"], "FAIL")],
)
def test_jurisdiction_uses_exact_case_insensitive_state_match(
    operating_states,
    expected_status,
):
    tender = _tender(delivery_locations=[{"state": "uttarakhand"}])

    gate = _gate(
        evaluate_hard_gates(_profile(operating_states=operating_states), tender),
        "Jurisdiction",
    )

    assert gate["status"] == expected_status


@pytest.mark.parametrize(
    ("exclusions", "scope", "expected_status"),
    [
        (["Civil Work"], "Civil works are excluded from this scope.", "FAIL"),
        (["Restricted Work"], "General supply and support.", "PASS"),
    ],
)
def test_bidder_exclusion_clause_match(exclusions, scope, expected_status):
    tender = _tender(scope_of_work={"summary": scope})
    tender["eligibility_criteria"]["required_certifications"] = ["ISO 9001"]

    gate = _gate(
        evaluate_hard_gates(_profile(exclusions=exclusions, certifications=["ISO 9001"]), tender),
        "Certification / Exclusion",
    )

    assert gate["status"] == expected_status


def test_missing_required_certification_fails_compliance_gate():
    tender = _tender(eligibility_criteria={
        "min_avg_annual_turnover": 100,
        "min_experience_years": 3,
        "required_certifications": ["Required certification"],
    })

    gate = _gate(evaluate_hard_gates(_profile(), tender), "Certification / Exclusion")

    assert gate["status"] == "FAIL"
    assert "required certification" in gate["reason"].lower()
