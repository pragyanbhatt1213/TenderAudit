import copy

import pytest

from eval.batch_d2.score_conditions_v2 import norm, past_performance_ok


def valid_row(condition_text: str = "The Bidder or its OEM should have supplied same or similar Category Products for 60% of bid quantity, in at least one of the last three Financial years, to any Central / State Govt Organization / PSU. Copies of relevant contracts (proving supply of cumulative order quantity in any one financial year) to be submitted along with bid."):
    return {
        "category": "past_performance",
        "percentage_of_bid_quantity": "60",
        "minimum_qualifying_years": 1,
        "lookback_years": 3,
        "lookback_basis": "financial_years",
        "subject": "bidder_or_oem",
        "product_scope": "same_or_similar",
        "qualifying_buyers": ["central_government", "state_government", "psu"],
        "supply_basis": "cumulative_order_quantity_in_any_one_financial_year",
        "evidence_required": "relevant_contracts",
        "verification_status": "source_verified",
        "source": {"page": 4, "exact_text": condition_text},
    }


@pytest.mark.parametrize("condition_text", [
    "The Bidder or its OEM should have supplied same or similar Category Products for 60% of bid quantity, in at least one of the last three Financial years, to any Central / State Govt Organization / PSU. Copies of relevant contracts proving supply of cumulative order quantity in any one financial year.",
    "Past\nPerformance:\nThe\nBidder\nor\nits\nOEM\nsupplied\nsame\nor\nsimilar\nCategory\nProducts\nfor\n60%\nof\nbid\nquantity\nin\none\nof\nthe\nlast\nthree\nFinancial\nyears\nto\nCentral\n/\nState\nGovt\nOrganization\n/\nPSU.\nCopies\nof\nrelevant\ncontracts\n(proving\nsupply\nof\ncumulative\norder\nquantity\nin\nany\none\nfinancial\nyear)",
    "Past\r\nPerformance:\r\nThe\r\nBidder\r\nor\r\nits\r\nOEM\r\n60%\r\nof\r\nbid\r\nquantity\r\nsame\r\nor\r\nsimilar\r\nproducts\r\nlast\r\nthree\r\nFinancial\r\nyears\r\nCentral\r\n/\r\nState\r\nGovt\r\nOrganization\r\n/\r\nPSU\r\nrelevant\r\ncontracts\r\ncumulative\r\norder\r\nquantity\r\nin\r\nany\r\none\r\nfinancial\r\nyear",
    "The   Bidder\tor\tits OEM supplied  60% of bid quantity of same or similar products in one of the last three Financial years to Central / State Govt Organization / PSU; relevant contracts and cumulative order quantity in any one financial year.",
    "The\u00a0Bidder or its\u00a0OEM supplied\u00a060%\u00a0of bid quantity of same or similar products in one of the last three Financial years to Central / State Govt Organization / PSU; relevant contracts and cumulative order quantity in any one financial year.",
])
def test_past_performance_accepts_real_whitespace_variants(condition_text):
    row = valid_row(condition_text)
    pages = {4: norm(condition_text)}
    assert past_performance_ok(row, 4, 60, pages)


@pytest.mark.parametrize("mutation,expected", [
    ("contaminated_citation", False),
    ("wrong_percentage", False),
    ("wrong_quantity_basis", False),
    ("missing_qualifying_year", False),
    ("wrong_cumulative", False),
    ("missing_proof", False),
    ("wrong_customer", False),
    ("wrong_subject", False),
    ("wrong_page", False),
    ("fabricated_quote", False),
    ("missing_structured_values", False),
    ("escaped_literal", False),
    ("unsupported_extra", False),
])
def test_past_performance_rejects_incorrect_outputs(mutation, expected):
    row = valid_row()
    page_text = norm(row["source"]["exact_text"])
    if mutation == "contaminated_citation":
        row["source"]["exact_text"] += " CONTAMINATED"
    elif mutation == "wrong_percentage":
        row["percentage_of_bid_quantity"] = "50"
    elif mutation == "wrong_quantity_basis":
        row["supply_basis"] = "total_order_quantity"
    elif mutation == "missing_qualifying_year":
        row["minimum_qualifying_years"] = None
    elif mutation == "wrong_cumulative":
        row["supply_basis"] = "separate_orders_across_multiple_years"
    elif mutation == "missing_proof":
        row["evidence_required"] = None
    elif mutation == "wrong_customer":
        row["qualifying_buyers"] = ["private_company"]
    elif mutation == "wrong_subject":
        row["subject"] = "bidder"
    elif mutation == "wrong_page":
        row["source"]["page"] = 5
    elif mutation == "fabricated_quote":
        row["source"]["exact_text"] = "The bidder must provide invented evidence."
    elif mutation == "missing_structured_values":
        row["percentage_of_bid_quantity"] = None
        row["source"]["exact_text"] = page_text
    elif mutation == "escaped_literal":
        row["source"]["exact_text"] = row["source"]["exact_text"].replace(" ", "\\n")
        page_text = row["source"]["exact_text"]
    elif mutation == "unsupported_extra":
        row["unsupported_extra_condition"] = "insurance"

    pages = {4: page_text}
    result = past_performance_ok(row, 4, 60, pages)
    assert result is expected


def test_past_performance_accepts_valid_multi_page_evidence():
    row = valid_row()
    row["sources"] = [
        {"page": 4, "exact_text": "The Bidder or its OEM supplied 60% of bid quantity for same or similar products in one of the last three Financial years."},
        {"page": 5, "exact_text": "Central / State Govt Organization / PSU. Relevant contracts proving cumulative order quantity in any one financial year."},
    ]
    row["source"] = row["sources"][0].copy()
    pages = {
        4: row["sources"][0]["exact_text"],
        5: row["sources"][1]["exact_text"],
    }
    assert past_performance_ok(row, 4, 60, pages)


def test_literal_backslash_n_is_not_normalized_as_whitespace():
    row = valid_row("Past\\nPerformance\\n60%\\nof bid quantity")
    pages = {4: row["source"]["exact_text"]}
    assert not past_performance_ok(row, 4, 60, pages)


def test_v3_rejects_bidder_and_oem_relationship():
    from eval.batch_d2.score_conditions_v3 import past_performance_ok

    row = valid_row(
        "The Bidder and its OEM supplied 60% of bid quantity for same or similar "
        "Category Products in one of the last three Financial years to any Central / "
        "State Govt Organization / PSU. Copies of relevant contracts proving supply "
        "of cumulative order quantity in any one financial year."
    )
    row["supplier_relationship"] = "AND"
    row["subject"] = "bidder_and_oem"
    assert not past_performance_ok(row, 4, 60, {4: row["source"]["exact_text"]})


def test_v3_accepts_bidder_or_oem_relationship():
    from eval.batch_d2.score_conditions_v3 import past_performance_ok

    row = valid_row()
    row["supplier_relationship"] = "OR"
    assert past_performance_ok(row, 4, 60, {4: row["source"]["exact_text"]})
