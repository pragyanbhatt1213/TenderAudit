import sys
import traceback
import faulthandler
import importlib.util
import tempfile
from pathlib import Path

import pytest

def test_pipeline_smoke_run():
    faulthandler.enable()
    sample_pdf = Path("dataset/globaltender1576.pdf")
    if not sample_pdf.exists():
        return
    from tender_extraction.config import config
    if not Path(config.llm.model_path).is_file():
        pytest.skip("Smoke run requires a configured local GGUF model.")
    if importlib.util.find_spec("llama_cpp") is None:
        pytest.skip("Smoke run requires llama-cpp-python.")
    # Pin provider to local so an incidentally-present API key in auto mode
    # does not reroute the smoke run to a cloud API.
    original_provider = config.llm.provider
    config.llm.provider = "local"
    try:
        from tender_extraction.main import TenderExtractionPipeline
        with tempfile.TemporaryDirectory(prefix="tenderaudit-smoke-") as temp_dir:
            pipeline = TenderExtractionPipeline(persist_dir=":memory:")
            result = pipeline.run(
                str(sample_pdf),
                str(Path(temp_dir) / "test_run.json"),
            )
    finally:
        config.llm.provider = original_provider
    assert "technical_specifications" in result
    print("SUCCESS")
    print(f"  Specs: {len(result.get('technical_specifications', []))}")
    print(f"  Deliverables: {len(result.get('scope_of_work', {}).get('deliverables', []))}")
    print(f"  Accuracy: {result.get('accuracy_score', 0):.1f}%")

if __name__ == "__main__":
    try:
        test_pipeline_smoke_run()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
