"""Focused tests for amendment comparison, page previews, and evaluation metrics."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pytest

from tender_extraction.corrigendum import diff_corrigendum


def _citation(text):
    return {
        "chunk_id": "amendment-page",
        "page": 2,
        "clause": "Amendment",
        "exact_text": text,
        "bbox": None,
    }


def test_corrigendum_detects_deadline_emd_and_boq_changes():
    base = {
        "metadata": {"submission_deadline": "2025-04-01"},
        "emd_and_exemptions": {"emd_amount": 100000, "mse_exemption_allowed": False},
        "boq_items": [{"item_name": "Equipment item", "quantity": 10, "key_specs": {}}],
    }
    amended = {
        "metadata": {
            "submission_deadline": "2025-04-15",
            "source": _citation("Submission deadline extended to 15 April 2025"),
        },
        "emd_and_exemptions": {
            "emd_amount": 100000,
            "mse_exemption_allowed": True,
            "source": _citation("MSE bidders are exempt from EMD"),
        },
        "boq_items": [{
            "item_name": "Equipment item",
            "quantity": 12,
            "key_specs": {},
            "source": _citation("Revised quantity: 12 units"),
        }],
    }

    report = diff_corrigendum(base, amended)
    deltas = {delta["field_path"]: delta for delta in report["deltas"]}

    assert deltas["metadata.submission_deadline"]["new_value"] == "2025-04-15"
    assert deltas["emd_and_exemptions.mse_exemption_allowed"]["old_value"] is False
    assert deltas["emd_and_exemptions.mse_exemption_allowed"]["new_value"] is True
    assert deltas["boq_items[equipment item].quantity"]["new_value"] == 12
    assert all(delta["impact_severity"] == "HIGH" for delta in deltas.values())
    assert all(delta["citation"]["page"] == 2 for delta in deltas.values())


def test_page_preview_returns_highlighted_png_and_validates_bounds(tmp_path, monkeypatch):
    fitz = pytest.importorskip("fitz")
    from PIL import Image
    import api.main as api_main

    pdf_path = tmp_path / "source.pdf"
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 100), "Highlighted evidence")
    document.save(pdf_path)
    document.close()

    monkeypatch.setattr(api_main, "UPLOAD_DIR", tmp_path)
    monkeypatch.setitem(api_main.jobs, "page-preview-test", {
        "status": "done",
        "file_path": str(pdf_path),
    })

    highlighted = api_main.get_job_page(
        "page-preview-test",
        1,
        bbox="65,80,220,110",
    )
    plain = api_main.get_job_page("page-preview-test", 1)

    assert highlighted.media_type == "image/png"
    assert highlighted.body != plain.body
    with Image.open(BytesIO(highlighted.body)) as image:
        assert image.format == "PNG"
        assert image.width > 0 and image.height > 0

    with pytest.raises(api_main.HTTPException) as below_range:
        api_main.get_job_page("page-preview-test", 0)
    assert below_range.value.status_code == 400
    with pytest.raises(api_main.HTTPException) as above_range:
        api_main.get_job_page("page-preview-test", 2)
    assert above_range.value.status_code == 404


def test_corrigendum_upload_uses_isolated_pipeline_and_persists_report(tmp_path, monkeypatch):
    import asyncio
    import json
    import api.main as api_main
    from fastapi import UploadFile
    import tender_extraction.main as extraction_main

    upload_dir = tmp_path / "uploads"
    output_dir = tmp_path / "outputs"
    upload_dir.mkdir()
    output_dir.mkdir()
    base_result_path = output_dir / "base.json"
    base_result_path.write_text(json.dumps({
        "metadata": {"submission_deadline": "2025-06-01"},
    }), encoding="utf-8")
    monkeypatch.setattr(api_main, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(api_main, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(api_main, "_MAX_FILE_SIZE_BYTES", 1024)
    monkeypatch.setitem(api_main.jobs, "base-job", {
        "status": "done",
        "result_path": str(base_result_path),
    })
    pipeline_jobs = []

    class StubPipeline:
        def __init__(self, job_id, persist_dir):
            pipeline_jobs.append(job_id)
            assert persist_dir == ":memory:"

        def run(self, file_path, output_path=None):
            assert Path(file_path).is_file()
            return {
                "metadata": {
                    "submission_deadline": "2025-06-15",
                    "source": _citation("Deadline extended to 15 June 2025"),
                },
            }

    monkeypatch.setattr(extraction_main, "TenderExtractionPipeline", StubPipeline)
    upload = UploadFile(filename="amendment.pdf", file=BytesIO(b"%PDF-1.7 test"))
    report = asyncio.run(api_main.upload_corrigendum("base-job", upload))

    assert len(pipeline_jobs) == 1
    assert pipeline_jobs[0].startswith("base-job_corr_")
    assert report["deltas"][0]["field_path"] == "metadata.submission_deadline"
    assert (output_dir / "base-job_corrigendum_diff.json").is_file()
    assert list(upload_dir.iterdir()) == []


def test_eval_metrics_are_deterministic_for_synthetic_samples():
    from tests.eval import evaluate_samples

    expected = {
        "metadata": {"tender_id": "RFP-1", "submission_deadline": "2025-05-01"},
        "emd_and_exemptions": {"emd_amount": 50000},
        "eligibility_criteria": {"min_experience_years": 2},
        "boq_items": [{"item_name": "Item A", "quantity": 4}],
        "technical_specifications": [{
            "component": "Item A",
            "specs": {"rating": "10 kW"},
            "source": {"exact_text": "rated at 10 kW"},
        }],
        "eligibility_status": "ELIGIBLE",
    }
    samples = [
        {
            "ground_truth": expected,
            "prediction": {
                **expected,
                "stage_latencies_seconds": {
                    "ingestion_ocr": 2.0,
                    "chunking_retrieval": 1.0,
                    "extraction": 3.0,
                    "validation": 0.5,
                },
            },
            "source_chunks": ["The offered Item A is rated at 10 kW."],
        },
        {
            "ground_truth": {"eligibility_status": "DISQUALIFIED"},
            "prediction": {"eligibility_status": "DISQUALIFIED"},
            "source_chunks": [],
        },
    ]

    first = evaluate_samples(samples)
    second = evaluate_samples(samples)

    assert first == second
    assert first["field_extraction_f1"]["macro"]["f1"] == 1.0
    assert first["grounding"] == {"verified": 1, "total": 1, "pass_rate": 1.0}
    assert first["hard_gate_eligibility"]["accuracy"] == 1.0
    assert first["hard_gate_eligibility"]["per_class"]["ELIGIBLE"] == {
        "precision": 1.0,
        "recall": 1.0,
    }
    assert first["latency_seconds"]["extraction"]["average_seconds"] == 3.0
