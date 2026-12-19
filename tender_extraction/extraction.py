"""
extraction.py -- Real LLM-powered extraction via llama-cpp-python.

Anti-hallucination strategy:
  - Chain-of-thought prompting (reason first, then format)
  - Few-shot examples in prompts (concrete input->output)
  - Explicit NOT_FOUND for missing fields
  - Source citations required for every extraction
  - Low temperature (0.05) + top_p + repeat_penalty for determinism
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import copy
import json
import logging
import re
import subprocess
import time
import threading
import queue
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Dict, Generator, List, Optional

from tender_extraction.native_runtime import prepare_native_runtime

prepare_native_runtime()

from rapidfuzz import fuzz

from tender_extraction.config import (
    config,
    get_runtime_api_key,
    get_runtime_mode,
)
from tender_extraction.normalization import parse_inr_amount
from tender_extraction.schemas import (
    TechnicalSpecification,
    ScopeOfWork,
    ProcurementExtraction,
    SourceCitation,
)

logger = logging.getLogger(__name__)

_LLM_TELEMETRY: ContextVar[Optional[dict[str, Any]]] = ContextVar(
    "tenderaudit_llm_telemetry", default=None
)


@contextmanager
def collect_llm_telemetry(
    backend: str,
) -> Generator[dict[str, Any], None, None]:
    telemetry: dict[str, Any] = {"backend": backend, "calls": []}
    token = _LLM_TELEMETRY.set(telemetry)
    try:
        yield telemetry
    finally:
        _LLM_TELEMETRY.reset(token)


_llm_instance = None
_llm_instance_key = None
_llm_lock = threading.Lock()
_llm_inference_lock = threading.Lock()

# Set while a local-model inference daemon thread holds _llm_inference_lock.
# Callers check this before spending their entire timeout budget waiting for
# the lock.  It is set just before worker.start() and cleared inside _run()'s
# finally block, immediately before the lock is released, so the two always
# move together.  Crucially, clearing this event does NOT release the lock —
# the lock is released in the same finally block a few lines later; we simply
# expose the "inference is running" state separately so callers can distinguish
# "lock is busy because inference is running" from "lock is free".
_inference_running = threading.Event()

_EOS = "</s>"
_LOCAL_MODELS = (
    ("qwen2.5-3b-local", "Qwen2.5-3B-Instruct-Q4_K_M.gguf"),
    ("qwen2.5-7b-local", "Qwen2.5-7B-Instruct-Q4_K_M.gguf"),
)


class _CloudProviderError(RuntimeError):
    pass


class _CloudLLM:
    def __init__(self, provider: str, api_key: str):
        self.provider = provider
        self._api_key = api_key

    def __call__(self, prompt: str, **kwargs):
        cloud_prompt = (
            prompt.replace("<s>", "")
            .replace("</s>", "")
            .replace("[INST]", "")
            .replace("[/INST]", "")
            .replace("<<SYS>>", "")
            .replace("<</SYS>>", "")
        )
        if self.provider == "gemini":
            try:
                from google import genai
            except ImportError as exc:
                raise _CloudProviderError(
                    "Gemini mode requires the optional google-genai package."
                ) from exc
            try:
                from google.genai import types

                client = genai.Client(
                    api_key=self._api_key,
                    http_options=types.HttpOptions(
                        timeout=int(config.llm.timeout_seconds * 1000)
                    ),
                )
            except (ImportError, AttributeError, TypeError):
                client = genai.Client(api_key=self._api_key)
            gen_config: dict = {
                "response_mime_type": "application/json",
                "max_output_tokens": kwargs.get("max_tokens", config.llm.max_tokens),
                "temperature": kwargs.get("temperature", config.llm.temperature),
            }
            # Gemini 3.8 Flash: thinking_budget is deprecated; thinking_level="LOW"
            # keeps structured extraction fast (~2-5 s) without waiting on
            # extended reasoning tokens. Fall back silently on older SDKs/models.
            try:
                gen_config["thinking_config"] = types.ThinkingConfig(
                    thinking_level="LOW"
                )
            except (AttributeError, TypeError):
                pass  # SDK version does not support thinking_config — no-op
            response = client.models.generate_content(
                model=config.llm.gemini_model,
                contents=cloud_prompt,
                config=gen_config,
            )
            candidates = getattr(response, "candidates", None) or []
            finish_reason = (
                getattr(candidates[0], "finish_reason", "")
                if candidates
                else ""
            )
            finish_name = getattr(finish_reason, "name", str(finish_reason)).upper()
            return {
                "choices": [{
                    "finish_reason": "length" if "MAX_TOKENS" in finish_name else "stop",
                    "text": getattr(response, "text", "") or "",
                }]
            }

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise _CloudProviderError(
                "OpenAI mode requires the optional openai package."
            ) from exc
        client = OpenAI(api_key=self._api_key, timeout=config.llm.timeout_seconds)
        response = client.chat.completions.create(
            model=config.llm.openai_model,
            messages=[{"role": "user", "content": cloud_prompt}],
            response_format={"type": "json_object"},
            max_tokens=kwargs.get("max_tokens", config.llm.max_tokens),
            temperature=kwargs.get("temperature", config.llm.temperature),
        )
        choice = response.choices[0]
        return {
            "choices": [{
                "finish_reason": choice.finish_reason,
                "text": choice.message.content or "",
            }]
        }


_llama_dll = None


def _preload_windows_llama() -> None:
    # Some llama-cpp-python wheels load with winmode=0, which ignores
    # AddDllDirectory. Load the installed DLL with normal safe search first.
    global _llama_dll
    if os.name != "nt" or _llama_dll is not None or "llama_cpp" in sys.modules:
        return
    import ctypes
    from importlib.util import find_spec
    spec = find_spec("llama_cpp")
    if spec and spec.origin:
        dll = Path(spec.origin).parent / "lib" / "llama.dll"
        if dll.is_file():
            _llama_dll = ctypes.WinDLL(str(dll.resolve()))


def llama_supports_gpu_offload() -> bool:
    try:
        _preload_windows_llama()
        from llama_cpp import llama_cpp

        return bool(llama_cpp.llama_supports_gpu_offload())
    except (ImportError, AttributeError, OSError, RuntimeError):
        return False


def _detect_gpu_details() -> tuple[Optional[str], Optional[float]]:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            check=True,
            text=True,
            timeout=3,
        )
        first_line = result.stdout.strip().splitlines()[0]
        name, memory_mb = (part.strip() for part in first_line.split(",", 1))
        return name, round(float(memory_mb) / 1024, 2)
    except (FileNotFoundError, IndexError, OSError, subprocess.SubprocessError, ValueError):
        try:
            import torch

            if torch.cuda.is_available():
                properties = torch.cuda.get_device_properties(0)
                return properties.name, round(properties.total_memory / (1024 ** 3), 2)
        except (ImportError, RuntimeError, AttributeError):
            pass
    return None, None


def resolve_llm_backend(require_credentials: bool = True) -> str:
    mode = get_runtime_mode()
    if mode == "auto":
        # Hardware-adaptive inference router:
        # 1. Cloud API if the user has explicitly configured a session API key.
        # 2. Local GPU if a CUDA-enabled llama.cpp build is available.
        # 3. Cloud API fallback if a key is present in the environment.
        # 4. Local CPU as the final zero-dependency path.
        if get_runtime_api_key("gemini"):
            return "gemini"
        if get_runtime_api_key("openai"):
            return "openai"
        return "local_gpu" if llama_supports_gpu_offload() else "local_cpu"
    if mode == "local":
        return "local_gpu" if llama_supports_gpu_offload() else "local_cpu"
    if mode in {"gemini", "openai"}:
        if require_credentials and not get_runtime_api_key(mode):
            raise RuntimeError(
                f"{mode.title()} mode requires an API key. Configure it in Inference Runtime."
            )
        return mode
    return mode


def _local_model_path(backend: str, vram_gb: Optional[float]) -> Path:
    configured = Path(config.llm.model_path)
    project_root = Path(__file__).resolve().parents[1]
    configured_path = configured if configured.is_absolute() else project_root / configured
    default_path = Path("models/Qwen2.5-3B-Instruct-Q4_K_M.gguf")
    if configured != default_path:
        return configured_path

    if backend == "local_gpu" and vram_gb is not None and vram_gb >= 7:
        model_7b = project_root / "models" / _LOCAL_MODELS[1][1]
        if model_7b.is_file():
            return model_7b
    if configured_path.is_file():
        return configured_path
    model_3b = project_root / "models" / _LOCAL_MODELS[0][1]
    downloaded = model_3b.with_name(model_3b.name.lower())
    return downloaded if downloaded.is_file() else model_3b


def get_runtime_status() -> Dict[str, Any]:
    mode = get_runtime_mode()
    backend = resolve_llm_backend(require_credentials=False)
    gpu_name, vram_gb = _detect_gpu_details()
    gpu_available = llama_supports_gpu_offload()
    active_key = (
        get_runtime_api_key(backend)
        if backend in {"gemini", "openai"}
        else None
    )
    model_root = Path(__file__).resolve().parents[1] / "models"
    local_models = [
        {
            "id": model_id,
            "name": model_name,
            "available": (model_root / model_name).is_file(),
        }
        for model_id, model_name in _LOCAL_MODELS
    ]
    return {
        "mode": mode,
        "resolved_backend": backend,
        "gpu_available": gpu_available,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "local_models": local_models,
        "has_gemini_key": bool(get_runtime_api_key("gemini")),
        "has_openai_key": bool(get_runtime_api_key("openai")),
        "cloud_provider": backend if backend in {"gemini", "openai"} else None,
        "api_key": "****" if active_key else None,
    }


def _normalize_procurement_amounts(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Convert model-generated procurement amounts while leaving citations verbatim."""
    normalized = copy.deepcopy(payload)
    root_threshold = normalized.pop("turnover_threshold", None)
    emd = normalized.get("emd_and_exemptions")
    if isinstance(emd, dict):
        if "emd_amount" in emd:
            emd["emd_amount"] = parse_inr_amount(emd["emd_amount"])
        if emd.get("exemption_conditions") is None:
            emd["exemption_conditions"] = []

    eligibility = normalized.get("eligibility_criteria")
    if not isinstance(eligibility, dict) and root_threshold is not None:
        eligibility = {}
        normalized["eligibility_criteria"] = eligibility
    if isinstance(eligibility, dict):
        alias_threshold = eligibility.pop("turnover_threshold", None)
        if eligibility.get("similar_work_criteria") is None:
            eligibility["similar_work_criteria"] = []
        if eligibility.get("required_certifications") is None:
            eligibility["required_certifications"] = []
        if eligibility.get("min_avg_annual_turnover") in (None, "", "NOT_FOUND"):
            threshold = alias_threshold if alias_threshold is not None else root_threshold
            if threshold is not None:
                eligibility["min_avg_annual_turnover"] = threshold
        if "min_avg_annual_turnover" in eligibility:
            eligibility["min_avg_annual_turnover"] = parse_inr_amount(
                eligibility["min_avg_annual_turnover"]
            )
    for key in ("boq_items", "delivery_locations", "compliance_red_flags"):
        if normalized.get(key) is None:
            normalized[key] = []
    cleaned_boq = []
    for item in normalized.get("boq_items", []):
        if not isinstance(item, dict):
            continue
        name = str(item.get("item_name") or "").strip()
        if not name or name.upper() in {"NOT_FOUND", "NOT FOUND"}:
            continue
        item = copy.deepcopy(item)
        if isinstance(item, dict) and item.get("key_specs") is None:
            item["key_specs"] = {}
        cleaned_boq.append(item)
    normalized["boq_items"] = cleaned_boq
    cleaned_flags = []
    for item in normalized.get("compliance_red_flags", []):
        if not isinstance(item, dict):
            continue
        title = str(item.get("clause_title") or "").strip()
        severity = str(item.get("severity") or "").upper()
        description = str(item.get("description") or "").strip()
        if (
            not title
            or title.upper() in {"NOT_FOUND", "NOT FOUND"}
            or severity not in {"HIGH", "MEDIUM", "LOW"}
            or not description
            or description.upper() in {"NOT_FOUND", "NOT FOUND"}
        ):
            continue
        cleaned_flags.append(item)
    normalized["compliance_red_flags"] = cleaned_flags
    return normalized


_SPEC_SYSTEM = (
    "You are a professional tender document analyst with 20 years of experience in procurement. "
    "Your goal is to extract technical specifications with absolute precision. "
    "Respond ONLY with a valid JSON object. No markdown, no pre-amble, no post-amble.\n"
    "Source evidence may be in English or Hindi (Devanagari). Translate extracted values into clear English, "
    "but preserve source.exact_text verbatim in its original language. Convert Indian currency amounts written "
    "with digits or words into exact numeric values in INR; for example, रू0 1,66,000 is 166000 and "
    "एक करोड़ पांच लाख तीस हजार is 10530000 INR. Do not estimate.\n"
    "CRITICAL RULES:\n"
    "1. VERBATIM EXTRACTION: Copy technical values, units, and tolerances EXACTLY as they appear in the source text.\n"
    "2. EXHAUSTIVE: Extract EVERY specification found in the provided context. Do not summarize.\n"
    "3. NO HALLUCINATION: If a value is not explicitly stated, do not guess. Set confidence below 0.3.\n"
    "4. SOURCES: You MUST provide the exact 'exact_text' snippet from the document for every item.\n"
    "5. COMPLEX SPECS: If multiple values belong to one component (e.g., 'Pump: 5HP, 2000 RPM'), group them in the 'specs' dictionary."
)

_SPEC_FEW_SHOT = (
    'EXAMPLE INPUT:\n'
    '"Section 4.1: Diesel Generator Set - 500 kVA rating, 1500 RPM, water cooled, '
    'fuel consumption 75 L/hr at full load, noise level < 75 dB at 1m."\n\n'
    'EXAMPLE OUTPUT:\n'
    '{"technical_specifications": [{'
    '"component": "Diesel Generator Set", '
    '"specs": {"rating": "500 kVA", "speed": "1500 RPM", "cooling": "water cooled", '
    '"fuel_consumption": "75 L/hr at full load", "noise_level": "< 75 dB at 1m"}, '
    '"source": {"page": 12, "clause": "4.1", '
    '"exact_text": "Diesel Generator Set - 500 kVA rating, 1500 RPM, water cooled"}, '
    '"confidence": 0.98}]}'
)

_SPEC_INSTRUCTIONS = (
    "Carefully analyze the following tender document chunks. "
    "Identify every technical parameter, material requirement, and equipment specification.\n\n"
    "{few_shot}\n\n"
    "Format your output as a JSON object with a 'technical_specifications' list.\n"
    "Each item MUST include:\n"
    "- 'component': The name of the item or system.\n"
    "- 'specs': A dictionary of parameters (e.g., {'Power': '5kW', 'Weight': '20kg'}).\n"
    "- 'source': {'chunk_id': 'string', 'page': int, 'clause': 'string', 'exact_text': 'verbatim quote', 'bbox': [x0, y0, x1, y1] or null}.\n"
    "- 'confidence': A score from 0.0 to 1.0.\n"
    "Use 'NOT_FOUND' or null for missing source values; never infer or invent details. "
    "Keep source.exact_text verbatim, including its original language and punctuation.\n\n"
    "DOCUMENT CONTEXT:\n{context}"
)

_SCOPE_SYSTEM = (
    "You are a professional tender document analyst. "
    "Extract the Scope of Work accurately. Respond ONLY with valid JSON."
)

_SCOPE_INSTRUCTIONS = (
    "Analyze the tender text and extract the formal Scope of Work. "
    "Evidence may be in English or Hindi (Devanagari); translate extracted values into clear English, "
    "while keeping source quotations verbatim in their original language. Convert Indian currency amounts "
    "written with digits or words into exact numeric INR values; for example, रू0 1,66,000 is 166000 and "
    "एक करोड़ पांच लाख तीस हजार is 10530000 INR. Do not estimate.\n\n"
    "Return a JSON object with 'scope_of_work' containing:\n"
    "- 'summary': A high-level description (copy key sentences).\n"
    "- 'deliverables': A list of specific items to be supplied/done.\n"
    "- 'exclusions': Items explicitly mentioned as NOT part of the contract.\n"
    "- 'locations': Sites, cities, or buildings mentioned.\n"
    "- 'references': Clause numbers related to scope.\n"
    "Use 'NOT_FOUND', empty lists, or null for absent information; do not infer missing details.\n\n"
    "CONTEXT:\n{context}"
)

_QA_SYSTEM = (
    "You answer questions about one tender document using ONLY the provided evidence. "
    "If the answer is not explicitly supported, say that it is not found in the document. "
    "Return ONLY valid JSON."
)

_QA_INSTRUCTIONS = (
    'Return ONLY valid JSON with keys "answer", "citations", and "confidence".\n'
    '- "answer": concise bullet points with exact figures, units, and dates when present. Do not combine distinct requirements into a vague summary.\n'
    '- "citations": array of objects with "page", "chunk_id", and "quote". Cite material facts with up to 5 citations.\n'
    '- "confidence": one of "HIGH", "MEDIUM", "LOW" (MUST BE IN QUOTES).\n\n'
    'EXAMPLE OUTPUT:\n'
    '{\n'
    '  "answer": "The main technical requirements are:\\n- Voltage: 220V\\n- Power: 500kW\\n- Material: Stainless Steel 304",\n'
    '  "citations": [{"page": 4, "chunk_id": "chunk_0", "quote": "System must operate at 220V, 500kW and be constructed of Stainless Steel 304."}],\n'
    '  "confidence": "HIGH"\n'
    '}\n\n'
    'If the answer is not present, set "answer" to "NOT_FOUND in provided document context" and use an empty citations array.\n\n'
    'QUESTION:\n{question}\n\n'
    'DOCUMENT TOPIC:\n{topic}\n\n'
    'STRUCTURED EXTRACTION DIGEST:\n{digest}\n\n'
    'DOCUMENT EVIDENCE:\n{context}'
)

_PROCUREMENT_SYSTEM = (
    "You are a government tender and procurement compliance analyst. "
    "Extract key procurement metadata, EMD terms, eligibility criteria, BOQ items, delivery locations, "
    "and compliance red flags from the tender document evidence. "
    "Source evidence may be in English or Hindi (Devanagari). Translate extracted values into clear English, "
    "but preserve source exact_text verbatim in its original language. Convert Indian currency amounts written "
    "with digits or words into exact numeric INR values; for example, रू0 1,66,000 is 166000 and "
    "एक करोड़ पांच लाख तीस हजार is 10530000 INR. Do not estimate. "
    "Respond ONLY with a valid JSON object. No markdown, no pre-amble, no post-amble."
)

_PROCUREMENT_INSTRUCTIONS = (
    "Extract structured procurement details from the tender context.\n"
    "Return a JSON object with:\n"
    "- 'metadata': {'tender_id': string or null, 'published_date': string or null, 'submission_deadline': string or null, 'bid_opening_date': string or null, 'bid_validity_days': int or null, 'issuing_authority': string or null, 'department_or_ministry': string or null, 'is_corrigendum': bool, 'base_tender_id': string or null, 'source': citation object or null}\n"
    "- 'emd_and_exemptions': {'emd_required': bool or null (false only for an explicit no-deposit clause; cite it), 'emd_amount': float or null, 'currency': string, 'epbg_percentage': float or null, 'mse_exemption_allowed': bool or null, 'startup_exemption_allowed': bool or null, 'mse_exemption_status': not_stated|allowed|not_allowed|conditional|ambiguous|conflict, 'startup_exemption_status': same enum, 'exemption_conditions': [string], 'source': citation object or null}\n"
    "- 'eligibility_criteria': {'min_avg_annual_turnover': float or null, 'turnover_years': int or null, 'mse_turnover_relaxation': bool or null, 'mse_turnover_relaxation_status': not_stated|allowed|not_allowed|conditional|ambiguous|conflict, 'min_experience_years': int or null, 'similar_work_criteria': [string], 'mse_experience_relaxation': bool or null, 'mse_experience_relaxation_status': same enum, 'required_certifications': [string], 'source': citation object or null}\n"
    "- 'boq_items': [{'item_name': string, 'category': string or null, 'quantity': float or null, 'unit': string or null, 'key_specs': dict, 'delivery_timeline_days': int or null, 'option_clause_pct': float or null, 'source': citation object or null}]\n"
    "- 'delivery_locations': [{'location_name': string or null, 'city': string or null, 'district': string or null, 'state': string or null, 'quantity': float or null, 'source': citation object or null}]\n"
    "- 'compliance_red_flags': [{'clause_title': string, 'severity': 'HIGH'|'MEDIUM'|'LOW', 'description': string, 'source': citation object or null}]\n\n"
    "Use null or 'NOT_FOUND' when a scalar value is absent, and empty lists when no entries are present. "
    "Keep descriptive strings and each list item concise (120 characters maximum). For each source.exact_text, "
    "include only a contiguous verbatim excerpt of at most 120 characters, not a full paragraph; "
    "do not repeat evidence. A citation object has 'chunk_id', 'page', 'clause', 'exact_text', and "
    "'bbox' (null if unavailable). "
    "Keep submission separate from opening. Never use estimated cost or ePBG as EMD. "
    "Use null for exemption or relaxation booleans unless the cited text establishes them. "
    "Separate bidder turnover from OEM turnover and contract duration from past experience. "
    "Leave conflicting values null. Preserve source quotations verbatim.\n\n"
    "DOCUMENT CONTEXT:\n{context}"
)

_COMPACT_PROCUREMENT_INSTRUCTIONS = (
    "Extract only procurement facts that are unresolved in the tender context.\n"
    "Return only JSON properties supported by explicit evidence. Use null for unknown "
    "values and empty arrays when no entries are found. Never infer amounts or exemptions.\n"
    "Metadata may include tender_id and submission_deadline; EMD may include emd_required, "
    "emd_amount, currency, epbg_percentage, epbg_months and exemption_conditions; "
    "eligibility may include min_avg_annual_turnover, turnover_years, min_experience_years, "
    "similar_work_criteria and required_certifications; BOQ items may include item_name, "
    "quantity, unit and key_specs; delivery_locations may include location_name; "
    "compliance_red_flags may include clause_title, severity and description.\n"
    "Every populated fact must carry a source citation with chunk_id, page, clause, "
    "verbatim exact_text and bbox. Keep bidder turnover separate from OEM turnover and "
    "EMD separate from ePBG. Leave conflicting values null.\n\n"
    "DOCUMENT CONTEXT:\n{context}"
)


def _count_tokens(text: str) -> int:
    # Use the same tokenizer and chat markers as llama.cpp generation.
    # Character estimates severely undercount Devanagari text.
    tokenize = getattr(_llm_instance, "tokenize", None)
    if callable(tokenize) and get_runtime_mode() not in ("gemini", "openai"):
        return len(tokenize(text.encode("utf-8"), add_bos=True, special=True))
    try:
        import tiktoken
        enc = tiktoken.get_encoding(config.chunking.tiktoken_model)
        return len(enc.encode(text))
    except Exception:
        return max(1, len(text) // 4)


class LLMProgressIndicator:
    def __init__(self, message: str = "LLM generating"):
        self.message = message
        self.running = False
        self.thread = None
        self.start_time = None

    def _run(self):
        chars = "|/-\\"
        i = 0
        while self.running:
            elapsed = time.time() - self.start_time
            sys.stderr.write(
                f"\r  {chars[i % len(chars)]} {self.message}... ({elapsed:.0f}s)"
            )
            sys.stderr.flush()
            time.sleep(0.1)
            i += 1
        sys.stderr.write(f"\r  * {self.message} complete.          \n")
        sys.stderr.flush()

    def __enter__(self):
        self.running = True
        self.start_time = time.time()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.running = False
        self.thread.join()


def load_model():
    global _llm_instance, _llm_instance_key
    backend = resolve_llm_backend()
    if backend in {"gemini", "openai"}:
        api_key = get_runtime_api_key(backend)
        if not api_key:
            raise RuntimeError(
                f"{backend.title()} mode requires an API key. Configure it in Inference Runtime."
            )
        return _CloudLLM(backend, api_key)

    supports_gpu_offload = llama_supports_gpu_offload()
    if backend == "local_gpu" and not supports_gpu_offload:
        raise RuntimeError(
            "Local GPU inference is unavailable in this llama.cpp build. "
            "Choose Auto or Local CPU, or install a CUDA-enabled llama-cpp-python build."
        )
    gpu_name, vram_gb = _detect_gpu_details()
    model_path = _local_model_path(backend, vram_gb)
    if not model_path.exists():
        raise RuntimeError(f"LLM model not found at: {model_path}")

    configured_mode = get_runtime_mode()
    n_gpu_layers = (
        config.llm.n_gpu_layers
        if configured_mode == "local" and supports_gpu_offload
        else -1 if backend == "local_gpu"
        else 0
    )
    model_key = (str(model_path.resolve()), n_gpu_layers)
    if _llm_instance is not None:
        if _llm_instance_key == model_key:
            return _llm_instance

    with _llm_lock:
        if _llm_instance is not None and _llm_instance_key == model_key:
            return _llm_instance

        _prepare_llama_dll_paths()
        from llama_cpp import Llama, llama_cpp

        if _llm_instance is not None:
            if not _llm_inference_lock.acquire(timeout=config.llm.timeout_seconds):
                raise TimeoutError(
                    "Cannot switch local models while a previous inference is running."
                )
            try:
                close = getattr(_llm_instance, "close", None)
                if callable(close):
                    close()
                _llm_instance = None
                _llm_instance_key = None
            finally:
                _llm_inference_lock.release()

        logger.info(
            "Loading text model %s with %s",
            Path(model_path).name,
            (
                f"GPU offload ({gpu_name or 'CUDA device'}"
                f"{f', {vram_gb:g} GB VRAM' if vram_gb is not None else ''})"
                if n_gpu_layers != 0
                else "CPU-only inference"
            ),
        )
        model_options = {
            "model_path": str(model_path),
            "n_ctx": config.llm.n_ctx,
            "n_batch": config.llm.n_batch,
            "n_gpu_layers": n_gpu_layers,
            "n_threads": config.llm.n_threads,
            "use_mmap": False,
            "verbose": False,
        }
        try:
            _llm_instance = Llama(**model_options)
        except Exception as exc:
            if n_gpu_layers == 0 or configured_mode == "local_gpu":
                raise
            logger.warning(
                "GPU model initialization failed (%s); retrying with CPU offload.",
                type(exc).__name__,
            )
            model_options["n_gpu_layers"] = 0
            _llm_instance = Llama(**model_options)
        _llm_instance_key = (
            str(model_path.resolve()),
            model_options["n_gpu_layers"],
        )
    return _llm_instance


def _prepare_llama_dll_paths() -> None:
    prepare_native_runtime()

def _get_json_grammar(schema: Optional[Dict[str, Any]] = None):
    if schema is None:
        return None
    try:
        from llama_cpp import LlamaGrammar
        if hasattr(LlamaGrammar, "from_json_schema"):
            return LlamaGrammar.from_json_schema(json.dumps(schema))
        logger.warning(
            "Installed llama-cpp-python does not support JSON-schema grammar; "
            "outputs will be repaired and validated after generation."
        )
    except Exception as exc:
        logger.warning(
            "Could not compile JSON-schema grammar; outputs will be repaired "
            "and validated after generation: %s",
            exc,
        )
    return None


def _require_schema_fields(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Make every declared object key explicit in grammar-constrained output."""
    normalized = json.loads(json.dumps(schema))

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            properties = node.get("properties")
            if isinstance(properties, dict):
                node["required"] = list(properties)
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(normalized)
    return normalized


def _validate_schema_fields(value: Any, schema: Dict[str, Any]) -> None:
    """Reject omitted schema keys before Pydantic applies any model defaults."""
    root = schema

    def validate(current: Any, current_schema: Dict[str, Any], location: str) -> None:
        reference = current_schema.get("$ref")
        if reference:
            definition_name = reference.rsplit("/", 1)[-1]
            current_schema = root.get("$defs", {}).get(definition_name)
            if current_schema is None:
                raise ValueError(f"Unresolved JSON schema reference: {reference}")

        type_names = current_schema.get("type")
        if isinstance(type_names, list):
            if current is None:
                if "null" not in type_names:
                    raise ValueError(f"{location} does not allow null.")
                return
            python_type = (
                "object" if isinstance(current, dict)
                else "array" if isinstance(current, list)
                else "boolean" if isinstance(current, bool)
                else "integer" if isinstance(current, int)
                else "number" if isinstance(current, (int, float))
                else "string" if isinstance(current, str)
                else None
            )
            if python_type not in type_names:
                if python_type == "integer" and "number" in type_names:
                    python_type = "number"
            if python_type not in type_names:
                raise ValueError(f"{location} does not match its JSON schema.")
            current_schema = dict(current_schema)
            current_schema["type"] = python_type

        alternatives = current_schema.get("anyOf")
        if alternatives:
            if current is None:
                match = next(
                    (item for item in alternatives if item.get("type") == "null"),
                    None,
                )
            else:
                match = next(
                    (
                        item for item in alternatives
                        if item.get("type") != "null"
                    ),
                    None,
                )
            if match is None:
                raise ValueError(f"{location} does not match its JSON schema.")
            validate(current, match, location)
            return

        if current_schema.get("type") == "object" and isinstance(current, dict):
            required = current_schema.get("required", [])
            missing = [key for key in required if key not in current]
            if missing:
                raise ValueError(
                    f"{location} is missing required field(s): {', '.join(missing)}."
                )
            if current_schema.get("additionalProperties") is False:
                legacy_compat_keys = {
                    "mse_exemption_status",
                    "startup_exemption_status",
                    "mse_turnover_relaxation_status",
                    "mse_experience_relaxation_status",
                }
                unknown = sorted(
                    set(current)
                    - set(current_schema.get("properties", {}))
                    - legacy_compat_keys
                )
                if unknown:
                    raise ValueError(
                        f"{location} contains unknown field(s): {', '.join(unknown)}."
                    )
            for key, child_schema in current_schema.get("properties", {}).items():
                if key in current:
                    validate(current[key], child_schema, f"{location}.{key}")
        elif current_schema.get("type") == "array" and isinstance(current, list):
            item_schema = current_schema.get("items")
            if item_schema:
                for index, item in enumerate(current):
                    validate(item, item_schema, f"{location}[{index}]")

    validate(value, schema, "LLM output")


def _repair_json(raw: str) -> str:
    if not raw:
        return raw
    raw = re.sub(r"```(?:json)?", "", raw).strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1:
        candidate = raw[start:end+1]
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            def escape_newlines(match):
                return match.group(0).replace("\n", "\\n")
            candidate = re.sub(r'"[^"]*"', escape_newlines, candidate, flags=re.DOTALL)
            try:
                json.loads(candidate)
                return candidate
            except json.JSONDecodeError:
                pass
    return raw


def _repair_truncated_json(raw: str) -> str:
    """Recover the last syntactically complete JSON prefix from truncated output."""
    cleaned = re.sub(r"```(?:json)?", "", raw, flags=re.IGNORECASE).strip()
    starts = [position for position in (cleaned.find("{"), cleaned.find("[")) if position >= 0]
    if not starts:
        raise ValueError("Truncated LLM output contains no JSON object or array.")
    candidate = cleaned[min(starts):]

    try:
        json.loads(candidate)
        return candidate
    except json.JSONDecodeError:
        pass

    closing_for = {"{": "}", "[": "]"}
    stack: List[str] = []
    checkpoints: List[tuple[int, tuple[str, ...]]] = []
    in_string = False
    escaped = False

    for index, character in enumerate(candidate):
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue

        if character == '"':
            in_string = True
        elif character in closing_for:
            stack.append(closing_for[character])
            if len(stack) == 1:
                checkpoints.append((index + 1, tuple(stack)))
        elif character in "}]":
            if not stack or stack[-1] != character:
                break
            stack.pop()
            checkpoints.append((index + 1, tuple(stack)))
        elif character == ",":
            checkpoints.append((index, tuple(stack)))

    if not in_string:
        checkpoints.append((len(candidate), tuple(stack)))

    for position, open_closers in sorted(set(checkpoints), reverse=True):
        prefix = candidate[:position].rstrip()
        if not prefix:
            continue
        repaired = prefix + "".join(reversed(open_closers))
        try:
            json.loads(repaired)
            return repaired
        except json.JSONDecodeError:
            continue

    raise ValueError("Truncated LLM JSON could not be repaired to a valid value.")


def _salvage_json_objects(raw: str, array_key: str) -> List[Dict[str, Any]]:
    key_pos = raw.find(f'"{array_key}"')
    if key_pos == -1: return []
    array_start = raw.find("[", key_pos)
    if array_start == -1: return []
    recovered = []
    depth = 0
    object_start = None
    for idx in range(array_start, len(raw)):
        char = raw[idx]
        if char == "{":
            if depth == 0: object_start = idx
            depth += 1
        elif char == "}" and depth > 0:
            depth -= 1
            if depth == 0 and object_start is not None:
                try:
                    recovered.append(json.loads(raw[object_start:idx+1]))
                except:
                    pass
                object_start = None
    return recovered


def extract_specifications(retrieved_chunks: List[Dict[str, Any]], topic: str = "") -> List[Dict[str, Any]]:
    if not retrieved_chunks:
        return []

    llm = load_model()
    all_specs = []
    technical_schema = TechnicalSpecification.model_json_schema()
    spec_schema = {
        "$defs": technical_schema.get("$defs", {}),
        "type": "object",
        "properties": {
            "technical_specifications": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": technical_schema["properties"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["technical_specifications"],
        "additionalProperties": False,
    }
    spec_schema = _require_schema_fields(spec_schema)
    prompt = _build_bounded_prompt(
        retrieved_chunks,
        lambda context: build_spec_prompt(context, topic),
    )
    try:
        raw = _call_llm(
            llm,
            prompt,
            "Extracting specifications",
            grammar=_get_json_grammar(spec_schema),
            max_tokens=1024,
        )
    except TimeoutError as exc:
        raise TimeoutError("AI specification generation timed out") from exc
    repaired = _repair_json(raw)
    parsed = json.loads(repaired)
    _validate_schema_fields(parsed, spec_schema)
    specs = parsed.get("technical_specifications")
    if not isinstance(specs, list):
        raise ValueError("LLM output is missing the technical_specifications list.")
    all_specs.extend(
        TechnicalSpecification.model_validate(spec).model_dump()
        for spec in specs
    )
    
    seen = set()
    deduped = []
    for s in all_specs:
        key = (s.get("component") or "").strip().lower()
        if key and key not in seen:
            seen.add(key)
            deduped.append(s)
        elif not key: deduped.append(s)
    return deduped


def extract_scope_of_work(retrieved_chunks: List[Dict[str, Any]], topic: str = "") -> Dict[str, Any]:
    empty = {"summary": "", "deliverables": [], "exclusions": [], "locations": [], "references": []}
    if not retrieved_chunks:
        return empty

    llm = load_model()
    scope_schema = {
        "type": "object",
        "properties": {
            "scope_of_work": ScopeOfWork.model_json_schema(),
        },
        "required": ["scope_of_work"],
        "additionalProperties": False,
    }
    scope_schema = _require_schema_fields(scope_schema)
    prompt = _build_bounded_prompt(
        retrieved_chunks,
        lambda context: build_scope_prompt(context, topic),
    )
    try:
        raw = _call_llm(
            llm,
            prompt,
            "Extracting scope of work",
            grammar=_get_json_grammar(scope_schema),
            max_tokens=768,
        )
    except TimeoutError as exc:
        raise TimeoutError("AI scope generation timed out") from exc
    parsed = json.loads(_repair_json(raw))
    _validate_schema_fields(parsed, scope_schema)
    return ScopeOfWork.model_validate(parsed.get("scope_of_work", parsed)).model_dump()


def extract_specifications_and_scope(
    retrieved_chunks: List[Dict[str, Any]], topic: str = ""
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if not retrieved_chunks:
        return [], ScopeOfWork().model_dump()

    llm = load_model()
    technical_schema = TechnicalSpecification.model_json_schema()
    schema = _require_schema_fields({
        "$defs": technical_schema.get("$defs", {}),
        "type": "object",
        "properties": {
            "technical_specifications": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": technical_schema["properties"],
                    "required": technical_schema.get("required", []),
                    "additionalProperties": False,
                },
            },
            "scope_of_work": ScopeOfWork.model_json_schema(),
        },
        "required": ["technical_specifications", "scope_of_work"],
        "additionalProperties": False,
    })
    topic_hint = f"Tender Topic: {topic}\n\n" if topic else ""
    prompt_token_limit = min(1800, config.llm.n_ctx - 512 - 128)
    if prompt_token_limit <= 0:
        raise ValueError(
            "LLM context must exceed the combined completion budget and safety margin."
        )
    prompt = _build_bounded_prompt(
        retrieved_chunks,
        lambda context: _build_mistral_prompt(
            _SPEC_SYSTEM + " " + _SCOPE_SYSTEM,
            topic_hint
            + "Extract technical specifications and scope of work using only the "
            "provided tender evidence. Preserve exact source quotations. For "
            "specifications, include component, specs, source and confidence. "
            "For scope, include summary, deliverables, exclusions, locations and "
            "references. Do not invent missing information.\n\nDOCUMENT CONTEXT:\n"
            + context,
        ),
        prompt_token_limit,
    )
    if _count_tokens(prompt) + 512 + 128 > config.llm.n_ctx:
        raise ValueError("Combined specification and scope prompt exceeds the configured context window.")
    try:
        raw = _call_llm(
            llm,
            prompt,
            "Extracting specifications and scope",
            grammar=_get_json_grammar(schema),
            max_tokens=512,
        )
    except TimeoutError as exc:
        raise TimeoutError("AI specification and scope generation timed out") from exc

    parsed = json.loads(_repair_json(raw))
    _validate_schema_fields(parsed, schema)
    raw_specs = parsed.get("technical_specifications")
    if not isinstance(raw_specs, list):
        raise ValueError("Combined LLM output is missing technical specifications.")
    specs = [
        TechnicalSpecification.model_validate(item).model_dump()
        for item in raw_specs
    ]
    deduped = []
    seen = set()
    for spec in specs:
        key = (spec.get("component") or "").strip().lower()
        if not key or key not in seen:
            deduped.append(spec)
            if key:
                seen.add(key)

    scope = ScopeOfWork.model_validate(parsed["scope_of_work"]).model_dump()
    return deduped, scope


def build_spec_prompt(context: str, topic: str = "") -> str:
    topic_hint = f"Tender Topic: {topic}\n\n" if topic else ""
    user_msg = topic_hint + _SPEC_INSTRUCTIONS.replace("{few_shot}", _SPEC_FEW_SHOT).replace("{context}", context)
    return _build_mistral_prompt(_SPEC_SYSTEM, user_msg)

def build_scope_prompt(context: str, topic: str = "") -> str:
    topic_hint = f"Tender Topic: {topic}\n\n" if topic else ""
    user_msg = topic_hint + _SCOPE_INSTRUCTIONS.replace("{context}", context)
    return _build_mistral_prompt(_SCOPE_SYSTEM, user_msg)

def build_qa_prompt(
    question: str,
    context: str,
    topic: str = "",
    structured_digest: str = "",
) -> str:
    user_msg = (
        _QA_INSTRUCTIONS
        .replace("{question}", question)
        .replace("{topic}", topic or "N/A")
        .replace("{digest}", structured_digest or "No structured extraction is available.")
        .replace("{context}", context)
    )
    return _build_mistral_prompt(_QA_SYSTEM, user_msg)


def _build_mistral_prompt(system_message: str, user_message: str) -> str:
    """
    Preserve the configured model path while selecting its expected prompt format.
    """
    if "qwen2.5" in config.llm.model_path.lower():
        return (
            f"<|im_start|>system\n{system_message}<|im_end|>\n"
            f"<|im_start|>user\n{user_message}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
    merged_message = f"{system_message}\n\n{user_message}".strip()
    return f"<s>[INST] {merged_message} [/INST]"

def answer_question(
    retrieved_chunks: List[Dict[str, Any]],
    question: str,
    topic: str = "",
    structured_digest: str = "",
) -> Dict[str, Any]:
    if not retrieved_chunks and not structured_digest:
        return {"answer": "NOT_FOUND", "citations": [], "confidence": "LOW"}
    llm = load_model()
    prompt = _build_bounded_prompt(
        retrieved_chunks[:20],
        lambda context: build_qa_prompt(question, context, topic, structured_digest),
    )
    try:
        raw = _call_llm(llm, prompt, "Answering", max_tokens=768)
    except (ValueError, TimeoutError, RuntimeError) as exc:
        logger.warning("Question answering failed: %s", exc)
        return {
            "answer": "The local model could not complete an answer before the response limit.",
            "citations": [],
            "confidence": "LOW",
        }
    try:
        import re
        fixed_raw = re.sub(r'"confidence"\s*:\s*(HIGH|MEDIUM|LOW)\b', r'"confidence": "\1"', raw, flags=re.IGNORECASE)
        if fixed_raw.count('{') > fixed_raw.count('}'):
            fixed_raw += '}'
            
        parsed = json.loads(_repair_json(fixed_raw))
        return parsed
    except Exception as e:
        logger.warning("QA JSON parse failed: %s. Raw: %s", e, raw)
        import re
        
        ans_match = re.search(r'"answer"\s*:\s*"((?:\\.|[^"\\])*)"', raw)
        answer_text = ans_match.group(1).replace('\\"', '"').replace('\\n', '\n') if ans_match else raw
        
        citations = []
        for cit_match in re.finditer(r'\{\s*"page"\s*:\s*(\d+).*?"quote"\s*:\s*"((?:\\.|[^"\\])*)"', raw, flags=re.DOTALL):
            page = int(cit_match.group(1))
            quote = cit_match.group(2).replace('\\"', '"').replace('\\n', '\n')
            citations.append({"page": page, "chunk_id": None, "quote": quote})
            
        conf_match = re.search(r'"confidence"\s*:\s*"?([A-Za-z]+)"?', raw)
        confidence = "LOW"
        if conf_match and conf_match.group(1).upper() in ("HIGH", "MEDIUM", "LOW"):
            confidence = conf_match.group(1).upper()
            
        return {"answer": answer_text, "citations": citations, "confidence": confidence}

def _build_context(
    retrieved_chunks: List[Dict[str, Any]],
    token_budget: int = 1800,
) -> str:
    if not retrieved_chunks: return ""

    candidates = sorted(
        _deduplicate_chunks(retrieved_chunks),
        key=lambda item: item.get("score", 0),
        reverse=True,
    )
    selected: List[Dict[str, Any]] = []

    def render(items: List[Dict[str, Any]]) -> str:
        ordered = sorted(
            items,
            key=lambda item: (
                item["chunk"].metadata.page,
                -item.get("score", 0),
            ),
        )
        parts = []
        current_sec = None
        for item in ordered:
            chunk = item["chunk"]
            if chunk.metadata.section != current_sec:
                current_sec = chunk.metadata.section
                if current_sec and current_sec not in ("Unknown", "Table"):
                    parts.append(f"\n[Section: {current_sec}]")
            parts.append(
                f"<tender_document page='{chunk.metadata.page}' id='{chunk.chunk_id}'>\n"
                f"{chunk.text}\n</tender_document>"
            )
        return "\n\n".join(parts)

    for candidate in candidates:
        proposed = render([*selected, candidate])
        if _count_tokens(proposed) <= token_budget:
            selected.append(candidate)

    return render(selected)


def _build_bounded_prompt(
    retrieved_chunks: List[Dict[str, Any]],
    prompt_builder: Callable[[str], str],
    max_input_tokens: int = 1800,
) -> str:
    empty_prompt = prompt_builder("")
    context_budget = max(0, max_input_tokens - _count_tokens(empty_prompt))
    while True:
        context = _build_context(retrieved_chunks, token_budget=context_budget)
        prompt = prompt_builder(context)
        prompt_tokens = _count_tokens(prompt)
        if prompt_tokens <= max_input_tokens:
            return prompt
        if not context:
            logger.warning(
                "Prompt instructions require %d tokens without document context; "
                "the requested input limit is %d.",
                prompt_tokens,
                max_input_tokens,
            )
            return prompt
        context_budget = max(0, context_budget - max(1, prompt_tokens - max_input_tokens))


def _deduplicate_chunks(chunks: List[Dict[str, Any]], threshold: float = 80.0) -> List[Dict[str, Any]]:
    if len(chunks) <= 1: return chunks
    result, seen = [], []
    for item in sorted(chunks, key=lambda x: x.get("score", 0), reverse=True):
        text = item["chunk"].text[:200].lower()
        if not any(fuzz.ratio(text, s) >= threshold for s in seen):
            result.append(item)
            seen.append(text)
    return result

def _response_text(response: Dict[str, Any], token_limit: int) -> str:
    choices = response.get("choices") or []
    if not choices:
        raise ValueError("LLM returned no completion choices.")
    choice = choices[0]
    text = (choice.get("text") or "").strip()
    if not text:
        raise ValueError("LLM returned an empty structured response.")
    if choice.get("finish_reason") == "length":
        try:
            return _repair_truncated_json(text)
        except ValueError as exc:
            raise ValueError(
                f"LLM output was truncated at max_tokens={token_limit}; "
                f"JSON recovery failed: {exc}"
            ) from exc
    return text


def _call_cloud_llm(
    llm: _CloudLLM,
    prompt: str,
    msg: str,
    token_limit: int,
) -> str:
    attempts = max(1, config.llm.max_retries)
    for attempt in range(1, attempts + 1):
        try:
            with LLMProgressIndicator(msg):
                response = llm(
                    prompt,
                    max_tokens=token_limit,
                    temperature=config.llm.temperature,
                    top_p=config.llm.top_p,
                    repeat_penalty=config.llm.repeat_penalty,
                )
            return _response_text(response, token_limit)
        except _CloudProviderError:
            raise
        except Exception as exc:
            logger.warning(
                "%s completion failed (%s), attempt %d/%d",
                llm.provider,
                type(exc).__name__,
                attempt,
                attempts,
            )
            if attempt == attempts:
                raise _CloudProviderError(
                    f"{llm.provider.title()} API completion failed. "
                    "Check the selected API key and network connection."
                ) from None
            time.sleep(config.llm.retry_base_delay * attempt)
    raise _CloudProviderError(f"{llm.provider.title()} API completion failed.")


def _call_llm_impl(
    llm,
    prompt: str,
    msg: str = "LLM generating",
    grammar=None,
    max_tokens: Optional[int] = None,
) -> str:
    """Dispatch a single LLM generation and return the raw text response.

    For cloud providers this delegates directly to ``_call_cloud_llm``.

    For local llama.cpp inference the design guarantees:

    * Serialized access — ``_llm_inference_lock`` is held for the entire
      duration of inference by the daemon worker thread.  It is released in
      the worker's ``finally`` block so it is always eventually freed even
      if the caller timed out.
    * No unsafe lock release — a caller timeout does *not* release the lock.
      The underlying inference continues to completion and only then frees
      the lock for the next caller.
    * Bounded background work — at most one daemon worker thread exists per
      outstanding inference.  Callers that time out waiting for the lock
      receive an immediate error rather than queuing a second worker.
    * No retry on timeout — retries are only performed for transient model
      *exceptions* (e.g. a model crash on the first attempt).  A timeout
      means the model is busy or slow; retrying immediately would start a
      second lock-wait cycle and waste the caller's deadline.

    Timeout cases distinguished:

    ``TimeoutError("Timed out waiting for the local model lock …")``
        The lock could not be acquired within ``timeout_sec``.  Inference may
        still be running in a previous daemon thread; that thread retains the
        lock until it finishes.  No new worker was started.

    ``TimeoutError("LLM inference timed out …")``
        The lock was acquired, a worker was started, but the generation did
        not complete within the remaining time budget.  The worker continues
        and will release the lock when it finishes.

    ``RuntimeError`` / any other exception
        Propagated from the model itself.
    """
    timeout_sec = config.llm.timeout_seconds
    token_limit = max_tokens if max_tokens is not None else config.llm.max_tokens
    if isinstance(llm, _CloudLLM):
        return _call_cloud_llm(llm, prompt, msg, token_limit)
    attempts = max(1, config.llm.max_retries)

    for attempt in range(1, attempts + 1):
        deadline = time.monotonic() + timeout_sec
        lock_acquired = False
        response: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)
        started = False

        def _run():
            try:
                kwargs = {
                    "max_tokens": token_limit,
                    "temperature": config.llm.temperature,
                    "top_p": config.llm.top_p,
                    "repeat_penalty": config.llm.repeat_penalty,
                    "stop": (
                        ["<|im_end|>"]
                        if "qwen2.5" in config.llm.model_path.lower()
                        else [_EOS]
                    ),
                }
                if grammar is not None:
                    kwargs["grammar"] = grammar
                outcome = (True, llm(prompt, **kwargs))
            except Exception as exc:
                outcome = (False, exc)
            finally:
                # Clear the running flag before releasing the lock so that
                # any thread that observes _inference_running cleared also
                # knows the lock is about to become (or already is) free.
                _inference_running.clear()
                _llm_inference_lock.release()
            response.put(outcome)

        try:
            # Fast path: if inference is already running, the lock is held by
            # the active daemon thread.  Rather than burning the caller's
            # entire timeout_sec on a lock-wait that will almost certainly
            # fail, check up-front and fail fast with a clear message.
            if _inference_running.is_set():
                raise TimeoutError(
                    "Local model inference is already in progress. "
                    "The previous request must complete before a new one can start."
                )

            lock_acquired = _llm_inference_lock.acquire(timeout=timeout_sec)
            if not lock_acquired:
                raise TimeoutError(
                    f"Timed out waiting for the local model lock after {timeout_sec}s"
                )

            # Set the running flag *after* acquiring the lock and *before*
            # starting the worker so that the flag is always consistent with
            # lock ownership.
            _inference_running.set()
            worker = threading.Thread(
                target=_run,
                name="tenderaudit-llm-inference",
                daemon=True,
            )
            with LLMProgressIndicator(msg):
                worker.start()
                started = True
                try:
                    remaining = max(0.0, deadline - time.monotonic())
                    succeeded, res = response.get(timeout=remaining)
                except queue.Empty as exc:
                    raise TimeoutError(
                        f"LLM inference timed out after {timeout_sec}s"
                    ) from exc
            if not succeeded:
                raise res
            return _response_text(res, token_limit)
        except TimeoutError as exc:
            logger.warning(
                "LLM inference timed out after %.1fs (attempt %d/%d)",
                timeout_sec,
                attempt,
                attempts,
            )
            # Do not retry on timeout: either the lock is held by an active
            # inference (retrying immediately would just time out again) or
            # the inference itself was slow (retrying would start a second
            # worker while the first may still be running).
            raise TimeoutError(str(exc)) from exc
        except Exception:
            if attempt == attempts:
                raise
            time.sleep(config.llm.retry_base_delay * attempt)
        finally:
            if lock_acquired and not started:
                # Lock was acquired but we never started the worker (e.g. an
                # exception between acquire and worker.start).  Release the
                # lock and clear the running flag so the system is consistent.
                _inference_running.clear()
                _llm_inference_lock.release()
    raise RuntimeError("LLM generation ended without a response.")


def _native_token_count(llm, text: str, *, add_bos: bool) -> Optional[int]:
    tokenize = getattr(llm, "tokenize", None)
    if not callable(tokenize):
        return None
    return len(tokenize(text.encode("utf-8"), add_bos=add_bos, special=True))


def _call_llm(
    llm,
    prompt: str,
    msg: str = "LLM generating",
    grammar=None,
    max_tokens: Optional[int] = None,
) -> str:
    telemetry = _LLM_TELEMETRY.get()
    if telemetry is None:
        return _call_llm_impl(llm, prompt, msg, grammar, max_tokens)

    started = time.perf_counter()
    prompt_tokens = _native_token_count(llm, prompt, add_bos=True)
    try:
        response = _call_llm_impl(llm, prompt, msg, grammar, max_tokens)
    except Exception as exc:
        telemetry["calls"].append({
            "operation": msg,
            "status": "failed",
            "error_type": type(exc).__name__,
            "duration_seconds": round(time.perf_counter() - started, 4),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": None,
        })
        raise

    telemetry["calls"].append({
        "operation": msg,
        "status": "completed",
        "duration_seconds": round(time.perf_counter() - started, 4),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": _native_token_count(llm, response, add_bos=False),
    })
    return response


_BID_SIGNALS = (
    re.compile(r"\bEMD\b|earnest money|bid security|धरोहर राशि", re.I),
    re.compile(r"turn\s*over|कारोबार", re.I),
    re.compile(r"experience|अनुभव", re.I),
    re.compile(r"bid end date|last date.{0,70}submission|अंतिम तिथि", re.I),
    re.compile(r"exemption|relaxation|छूट", re.I),
)


def _procurement_context(hits):
    """Prioritize short verbatim windows, retaining original IDs for grounding."""
    windows = {}
    priority = max((hit.get("score", 0) for hit in hits), default=0) + 1
    for signal in _BID_SIGNALS:
        for hit in hits:
            chunk = hit["chunk"]
            text = getattr(chunk, "text", "")
            match = signal.search(text)
            if not match:
                continue
            start = max(0, match.start() - 70)
            end = match.end() + 280
            if not re.search(r"\d|yes|no\b|nil|exempt|lakh|crore|लाख", text[start:end], re.I):
                continue
            windows.setdefault(chunk.chunk_id, []).append((start, end))
            break
    ranked = []
    for hit in hits:
        chunk = hit["chunk"]
        spans = windows.get(getattr(chunk, "chunk_id", None))
        if not spans:
            ranked.append(hit)
            continue
        merged = []
        for start, end in sorted(spans):
            if merged and merged[-1][1] >= start:
                merged[-1][1] = max(end, merged[-1][1])
            else:
                merged.append([start, end])
        for start, end in merged:
            excerpt = chunk.model_copy(update={"text": chunk.text[start:end]})
            ranked.append({**hit, "chunk": excerpt, "score": priority + len(spans)})
    return ranked


def _procurement_generation_schema() -> Dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [],
        "properties": {
            "metadata": {
                "type": ["object", "null"],
                "additionalProperties": False,
                "properties": {
                    "tender_id": {"type": ["string", "null"]},
                    "published_date": {"type": ["string", "null"]},
                    "submission_deadline": {"type": ["string", "null"]},
                    "bid_opening_date": {"type": ["string", "null"]},
                    "bid_validity_days": {"type": ["integer", "null"]},
                    "issuing_authority": {"type": ["string", "null"]},
                    "department_or_ministry": {"type": ["string", "null"]},
                    "is_corrigendum": {"type": "boolean"},
                    "base_tender_id": {"type": ["string", "null"]},
                    "buyer": {"type": ["string", "null"]},
                    "beneficiary": {"type": ["string", "null"]},
                    "source": ProcurementExtraction.model_json_schema()["$defs"]["SourceCitation"],
                },
            },
            "emd_and_exemptions": {
                "type": ["object", "null"],
                "additionalProperties": False,
                "properties": {
                    "emd_required": {"type": ["boolean", "null"]},
                    "emd_amount": {"type": ["number", "null"]},
                    "currency": {"type": "string"},
                    "epbg_percentage": {"type": ["number", "null"]},
                    "epbg_months": {"type": ["integer", "null"]},
                    "mse_exemption_allowed": {"type": ["boolean", "null"]},
                    "startup_exemption_allowed": {"type": ["boolean", "null"]},
                    "exemption_conditions": {"type": ["array", "null"], "items": {"type": "string"}},
                    "source": ProcurementExtraction.model_json_schema()["$defs"]["SourceCitation"],
                },
            },
            "eligibility_criteria": {
                "type": ["object", "null"],
                "additionalProperties": False,
                "properties": {
                    "min_avg_annual_turnover": {"type": ["number", "null"]},
                    "turnover_years": {"type": ["integer", "null"]},
                    "mse_turnover_relaxation": {"type": ["boolean", "null"]},
                    "min_experience_years": {"type": ["integer", "null"]},
                    "similar_work_criteria": {"type": ["array", "null"], "items": {"type": "string"}},
                    "mse_experience_relaxation": {"type": ["boolean", "null"]},
                    "required_certifications": {"type": ["array", "null"], "items": {"type": "string"}},
                    "source": ProcurementExtraction.model_json_schema()["$defs"]["SourceCitation"],
                },
            },
            "boq_items": {
                "type": ["array", "null"],
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "item_name": {"type": "string"},
                        "category": {"type": ["string", "null"]},
                        "quantity": {"type": ["number", "null"]},
                        "unit": {"type": ["string", "null"]},
                        "key_specs": {"type": ["object", "null"], "additionalProperties": {"type": "string"}},
                        "delivery_timeline_days": {"type": ["integer", "null"]},
                        "option_clause_pct": {"type": ["number", "null"]},
                        "source": ProcurementExtraction.model_json_schema()["$defs"]["SourceCitation"],
                    },
                    "required": ["item_name"],
                },
            },
            "delivery_locations": {
                "type": ["array", "null"],
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "location_name": {"type": ["string", "null"]},
                        "city": {"type": ["string", "null"]},
                        "district": {"type": ["string", "null"]},
                        "state": {"type": ["string", "null"]},
                        "quantity": {"type": ["number", "null"]},
                        "source": ProcurementExtraction.model_json_schema()["$defs"]["SourceCitation"],
                    },
                    "required": [],
                },
            },
            "compliance_red_flags": {
                "type": ["array", "null"],
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "clause_title": {"type": "string"},
                        "severity": {"type": "string", "enum": ["HIGH", "MEDIUM", "LOW"]},
                        "description": {"type": "string"},
                        "source": ProcurementExtraction.model_json_schema()["$defs"]["SourceCitation"],
                    },
                    "required": ["clause_title", "severity", "description"],
                },
            },
        },
    }


def extract_procurement_details(
    retrieved_chunks: List[Dict[str, Any]], topic: str = ""
) -> Dict[str, Any]:
    """
    Extract structured procurement details: metadata, EMD terms, eligibility criteria,
    BOQ items, delivery locations, and compliance red flags.
    """
    empty = {
        "metadata": None,
        "emd_and_exemptions": None,
        "eligibility_criteria": None,
        "boq_items": [],
        "delivery_locations": [],
        "compliance_red_flags": [],
    }
    if not retrieved_chunks:
        return empty

    llm = load_model()
    result = ProcurementExtraction()
    topic_hint = f"Tender Topic: {topic}\n\n" if topic else ""
    procurement_schema = _procurement_generation_schema()
    grammar = _get_json_grammar(procurement_schema)
    completion_token_limit = 512
    prompt_token_limit = min(
        1800,
        config.llm.n_ctx - completion_token_limit - 128,
    )
    if prompt_token_limit <= 0:
        raise ValueError(
            "LLM context must exceed the procurement completion limit plus "
            "the 128-token safety margin."
        )
    prompt = _build_bounded_prompt(
        _procurement_context(retrieved_chunks),
        lambda context: _build_mistral_prompt(
            _PROCUREMENT_SYSTEM,
            topic_hint + _COMPACT_PROCUREMENT_INSTRUCTIONS.replace("{context}", context),
        ),
        prompt_token_limit,
    )
    if _count_tokens(prompt) + completion_token_limit + 128 > config.llm.n_ctx:
        raise ValueError(
            "Procurement prompt and completion-token budget exceed the configured "
            "LLM context window."
        )
    try:
        raw = _call_llm(
            llm,
            prompt,
            "Extracting procurement details",
            grammar=grammar,
            max_tokens=completion_token_limit,
        )
    except TimeoutError as exc:
        raise TimeoutError("AI procurement generation timed out") from exc

    parsed_data = _normalize_procurement_amounts(
        json.loads(_repair_json(raw))
    )
    _validate_schema_fields(parsed_data, procurement_schema)
    parsed = ProcurementExtraction.model_validate(parsed_data)
    if parsed.emd_and_exemptions is not None:
        emd = parsed.emd_and_exemptions
        if emd.source is None and emd.emd_amount is not None:
            amount_text = str(int(emd.emd_amount)) if float(emd.emd_amount).is_integer() else str(emd.emd_amount)
            for hit in retrieved_chunks:
                chunk = hit.get("chunk")
                chunk_text = getattr(chunk, "text", "") if not isinstance(chunk, dict) else str(chunk.get("text") or "")
                if amount_text in chunk_text or str(emd.emd_amount) in chunk_text:
                    metadata = getattr(chunk, "metadata", None)
                    page = getattr(metadata, "page", 1) if metadata is not None else 1
                    chunk_id = getattr(chunk, "chunk_id", "") if not isinstance(chunk, dict) else str(chunk.get("chunk_id") or "")
                    if page and chunk_id:
                        emd.source = SourceCitation(
                            chunk_id=chunk_id,
                            page=int(page),
                            clause="EMD",
                            exact_text=chunk_text[:240],
                            bbox=None,
                        )
                        break
    # A schema placeholder is not a priced item or a billable quantity.
    parsed.boq_items = [
        item for item in parsed.boq_items
        if item.item_name.strip().upper() not in {"", "NOT_FOUND", "NOT FOUND"}
    ]
    for key in ("metadata", "emd_and_exemptions", "eligibility_criteria"):
        if getattr(result, key) is None and getattr(parsed, key) is not None:
            setattr(result, key, getattr(parsed, key))
    for key in ("boq_items", "delivery_locations", "compliance_red_flags"):
        current = getattr(result, key)
        for item in getattr(parsed, key):
            if item not in current:
                current.append(item)
    return result.model_dump()

if __name__ == "__main__":
    pass
