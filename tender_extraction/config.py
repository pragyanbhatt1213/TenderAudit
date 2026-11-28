"""
config.py — Central configuration for TenderAudit.

All tunable parameters are defined here. In production, 
these can be overridden by environment variables or configuration files.
"""

from dataclasses import dataclass, field
from typing import Optional
import os
import logging
import threading

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

LLM_PROVIDER_MODES = ("auto", "gemini", "openai", "local_gpu", "local_cpu", "local")
_runtime_lock = threading.RLock()
_session_api_keys: dict[str, str] = {}


@dataclass
class OCRConfig:
    """
    OCR and document rasterization settings.
    Supports pluggable backends: paddle (default), unlimited_ocr, and tesseract.
    """
    ocr_backend: str = os.getenv("OCR_BACKEND", "paddle")
    tesseract_cmd: str = os.getenv(
        "TESSERACT_CMD",
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if os.name == "nt"
        else "tesseract",
    )
    lang: str = os.getenv("OCR_LANG", "eng+hin")

    # Page classification thresholds for the Adaptive OCR Router
    min_native_chars: int = 150
    max_native_image_coverage: float = 0.35
    scanned_image_coverage_threshold: float = 0.45
    render_dpi: int = int(os.getenv("OCR_RENDER_DPI", "200"))

    # Scanned character threshold for fallback checks
    scanned_char_threshold: int = 50
    dpi: int = int(os.getenv("OCR_RENDER_DPI", "200"))

    deskew: bool = True
    denoise: bool = True
    contrast_enhance: bool = True
    
    # Multiprocessing for parallel OCR
    max_workers: int = min(
        4,
        max(1, int(os.getenv("OCR_MAX_WORKERS", str(os.cpu_count() or 1)))),
    )


@dataclass
class ChunkingConfig:
    """
    Chunking parameters.

    The 200-500 token range was chosen after testing with Mistral's context
    window. Chunks under 200 tokens lose too much context (section headers
    get orphaned from their content). Over 500 and the LLM starts ignoring
    content at the end of long chunks — classic "lost in the middle" problem.
    """
    min_chunk_tokens: int = 200
    max_chunk_tokens: int = 500
    overlap_tokens: int = 100
    tiktoken_model: str = "cl100k_base"


@dataclass
class RetrievalConfig:
    """
    Qdrant + cross-encoder reranking retrieval settings.

    Upgraded from FAISS+BM25 to Qdrant-backed parent/child retrieval with
    persistent collections and optional cross-encoder reranking.
    """
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    bm25_weight: float = 0.35
    embedding_weight: float = 0.65
    rerank_top_k: int = 10
    top_k: int = 10
    qdrant_path: str = "./qdrant_storage"
    require_gpu: bool = os.getenv("REQUIRE_GPU", "0") == "1"


@dataclass
class MultimodalConfig:
    """
    Optional vision model settings for structure-heavy pages.

    Default to the smaller Qwen2-VL 2B model and local-files-only loading so
    the main pipeline remains stable on 4 GB-class GPUs and test runs do not
    trigger surprise model downloads.
    """
    enabled: bool = os.getenv("MULTIMODAL_ENABLED", "0") == "1"
    model_name: str = os.getenv("MULTIMODAL_MODEL_NAME", "Qwen/Qwen2-VL-2B-Instruct")
    model_path: Optional[str] = os.getenv("MULTIMODAL_MODEL_PATH") or None
    local_files_only: bool = os.getenv("MULTIMODAL_LOCAL_ONLY", "1") == "1"
    use_gpu: bool = os.getenv("MULTIMODAL_USE_GPU", "1") == "1"
    max_new_tokens: int = int(os.getenv("MULTIMODAL_MAX_NEW_TOKENS", "768"))
    render_scale: float = float(os.getenv("MULTIMODAL_RENDER_SCALE", "2.0"))
    retry_page_without_tables: bool = os.getenv("MULTIMODAL_RETRY_EMPTY_PAGES", "1") == "1"


@dataclass
class LLMConfig:
    """
    Local LLM settings via llama-cpp-python.
    Supports Qwen2.5-3B, Qwen2.5-7B, and Mistral GGUF models.
    LLM_MODEL_PATH continues to override the selected model path.
    """
    provider: str = os.getenv("LLM_PROVIDER", "auto").strip().lower()
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    model_path: str = os.getenv(
        "LLM_MODEL_PATH",
        "models/Qwen2.5-3B-Instruct-Q4_K_M.gguf",
    )
    n_ctx: int = int(os.getenv("N_CTX", "4096"))
    n_threads: Optional[int] = 8
    n_gpu_layers: int = int(os.getenv("N_GPU_LAYERS", "-1"))
    n_batch: int = int(os.getenv("N_BATCH", "512"))
    require_gpu: bool = os.getenv("LLM_REQUIRE_GPU", "1") == "1"
    max_tokens: int = 1024
    temperature: float = 0.05
    top_p: float = 0.9
    repeat_penalty: float = 1.15
    max_retries: int = int(os.getenv("LLM_MAX_RETRIES", "1"))
    retry_base_delay: float = 2.0
    timeout_seconds: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "180.0"))
    
    # Multiprocessing for parallel LLM extraction
    max_workers: int = 2


@dataclass
class ValidationConfig:
    """
    Grounding verification thresholds.

    These thresholds control how strict we are about matching extracted
    text back to source chunks. We started with 0.80 for HIGH but that
    was too strict — legitimate paraphrases by the LLM were getting
    downgraded. 0.90 for exact matches and 0.60 for paraphrases works
    well in practice. The 0.40 minimum catches obvious hallucinations
    while still allowing fuzzy matches on OCR'd text (which often has
    minor character errors).
    """
    high_confidence_threshold: float = 0.90
    medium_confidence_threshold: float = 0.60
    min_grounding_ratio: float = 0.40


@dataclass
class Config:
    """Master config — instantiated once, used everywhere."""
    ocr: OCRConfig = field(default_factory=OCRConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    multimodal: MultimodalConfig = field(default_factory=MultimodalConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)

    max_file_size_mb: int = 50
    supported_formats: tuple = (".pdf", ".docx", ".jpg", ".jpeg", ".png")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    def __post_init__(self):
        """Validate config on startup so we fail fast instead of crashing
        30 minutes into a 45-minute extraction run."""
        if self.ocr.ocr_backend not in ("paddle", "unlimited_ocr", "tesseract"):
            raise ValueError(
                f"Unsupported OCR backend: {self.ocr.ocr_backend}. "
                "Allowed options: 'paddle', 'unlimited_ocr', 'tesseract'"
            )

        if self.llm.provider not in LLM_PROVIDER_MODES:
            raise ValueError(
                f"Unsupported LLM_PROVIDER: {self.llm.provider}. "
                f"Allowed options: {', '.join(LLM_PROVIDER_MODES)}"
            )

        if not 0 <= self.retrieval.bm25_weight <= 1:
            raise ValueError(f"BM25 weight must be [0,1], got {self.retrieval.bm25_weight}")
        if not 0 <= self.retrieval.embedding_weight <= 1:
            raise ValueError(f"Embedding weight must be [0,1], got {self.retrieval.embedding_weight}")

        weight_sum = self.retrieval.bm25_weight + self.retrieval.embedding_weight
        if abs(weight_sum - 1.0) > 0.01:
            logger.warning(
                "Retrieval weights sum to %.2f (expected 1.0). "
                "This may give unexpected ranking results.", weight_sum
            )


# Singleton — every module imports this same instance
config = Config()


def configure_runtime(
    mode: str,
    cloud_provider: Optional[str] = None,
    api_key: Optional[str] = None,
) -> None:
    """Update the process-local inference selection and optional session key."""
    normalized_mode = mode.strip().lower()
    if normalized_mode not in LLM_PROVIDER_MODES:
        raise ValueError(f"Unsupported inference mode: {mode}")

    selected_cloud = None
    if normalized_mode in {"gemini", "openai"}:
        selected_cloud = cloud_provider or normalized_mode
        if selected_cloud != normalized_mode:
            raise ValueError("cloud_provider must match the selected cloud mode.")
    elif cloud_provider is not None or (api_key and api_key.strip()):
        raise ValueError("API keys can only be supplied for a cloud inference mode.")

    with _runtime_lock:
        config.llm.provider = normalized_mode
        if selected_cloud and api_key and api_key.strip():
            _session_api_keys[selected_cloud] = api_key.strip()


def get_runtime_mode() -> str:
    with _runtime_lock:
        return config.llm.provider


def get_runtime_api_key(provider: str) -> Optional[str]:
    if provider not in {"gemini", "openai"}:
        return None
    environment_key = "GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"
    with _runtime_lock:
        return _session_api_keys.get(provider) or os.getenv(environment_key) or None


def has_runtime_api_key(provider: str) -> bool:
    return bool(get_runtime_api_key(provider))
