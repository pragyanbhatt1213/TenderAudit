from __future__ import annotations

import json

import pytest

from eval import run_benchmark


def test_ground_truth_has_fifteen_labeled_records():
    dataset = run_benchmark.load_ground_truth(
        run_benchmark.DEFAULT_GROUND_TRUTH
    )

    assert len(dataset["tenders"]) == 15
    assert len(run_benchmark.labeled_records(dataset)) == 15
    assert sum(
        record["ground_truth"] is None for record in dataset["tenders"]
    ) == 0


def test_dry_run_validates_and_formats_table_without_writing_results(capsys, tmp_path):
    output_json = tmp_path / "results.json"
    output_markdown = tmp_path / "results.md"

    exit_code = run_benchmark.main([
        "--dry-run",
        "--output-json",
        str(output_json),
        "--output-markdown",
        str(output_markdown),
        "--models",
        "qwen2.5-3b-local",
        "--ids",
        "3.pdf,7.pdf,8.pdf,11.pdf",
    ])
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "Ground truth valid: 15 tenders, 15 annotated, 0 pending." in output
    assert "Selected tenders: 4." in output
    assert "| Configuration | Status | PDFs |" in output
    assert "qwen2.5-3b-local" in output
    assert "qwen2.5-7b-local" not in output
    assert "gemini-flash-cloud" in output
    assert "n/a" in output
    assert not output_json.exists()
    assert not output_markdown.exists()


def test_select_records_preserves_id_order_and_applies_limit():
    records = [
        {"id": "1.pdf", "pdf": "1.pdf"},
        {"id": "3.pdf", "pdf": "3.pdf"},
        {"id": "7.pdf", "pdf": "7.pdf"},
    ]

    selected = run_benchmark.select_records(records, "7.pdf,3.pdf,1.pdf", limit=2)

    assert [record["id"] for record in selected] == ["7.pdf", "3.pdf"]


def test_select_records_rejects_unknown_ids():
    with pytest.raises(ValueError, match="Unknown tender ID"):
        run_benchmark.select_records([{"id": "1.pdf", "pdf": "1.pdf"}], "99.pdf")


def test_prediction_fields_map_nested_schema_and_normalize_values():
    prediction = run_benchmark._prediction_fields({
        "emd_and_exemptions": {"emd_amount": "रू0 1,66,000"},
        "eligibility_criteria": {
            "min_avg_annual_turnover": "1.05 Cr",
            "min_experience_years": "3.0",
        },
        "metadata": {"submission_deadline": "2026-12-09T17:00"},
        "delivery_locations": [{"city": "New Tehri"}],
        "scope_of_work": {"locations": ["New Tehri, Uttarakhand"]},
    })

    assert prediction == {
        "emd_amount": 166000,
        "turnover_threshold": 10500000,
        "min_experience_years": 3,
        "required_state": ["New Tehri, Uttarakhand"],
        "submission_deadline": "2026-12-09T17:00",
    }
    assert run_benchmark._equal(
        "required_state", "Uttarakhand", prediction["required_state"]
    )


def test_prediction_fields_accept_legacy_metadata_alias():
    prediction = run_benchmark._prediction_fields({
        "tender_metadata": {"submission_deadline": "2025-01-02"},
        "eligibility_criteria": {"turnover_threshold": "₹4,00,000"},
    })

    assert prediction["submission_deadline"] == "2025-01-02"
    assert prediction["turnover_threshold"] == 400000


def test_deadline_comparison_normalizes_indian_day_first_date_and_time():
    assert run_benchmark._equal(
        "submission_deadline",
        "2026-12-09T17:00",
        "09.12.2026 upto 17:00 Hrs.",
    )
    assert not run_benchmark._equal(
        "submission_deadline",
        "2026-12-09T17:00",
        "09.12.2026 upto 16:00 Hrs.",
    )


@pytest.mark.parametrize(
    "location",
    ["Gadhwal", "Tehri Garhwal", "Bhagirathi Bhawan; Bhagirathi", "Dehradun"],
)
def test_state_comparison_maps_indian_subregions(location):
    assert run_benchmark._equal("required_state", "Uttarakhand", [location])


def test_ground_truth_rejects_unsafe_pdf_path(tmp_path):
    data = json.loads(
        run_benchmark.DEFAULT_GROUND_TRUTH.read_text(encoding="utf-8")
    )
    data["tenders"][0]["pdf"] = "../outside.pdf"
    invalid_file = tmp_path / "invalid.json"
    invalid_file.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="Unsafe PDF filename"):
        run_benchmark.load_ground_truth(invalid_file)
