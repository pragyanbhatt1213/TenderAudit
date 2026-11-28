"""Prepare process settings and Windows DLL search paths for native runtimes."""

from __future__ import annotations

import contextlib
import logging
import os
import site
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)
_dll_directory_handles: list[Any] = []
_registered_dll_directories: set[str] = set()
_dll_directory_lock = threading.Lock()
_hf_model_load_lock = threading.Lock()


def configure_native_thread_defaults() -> None:
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")


def configure_huggingface_offline_defaults() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


configure_huggingface_offline_defaults()


def _is_huggingface_cache_miss(error: BaseException) -> bool:
    current: Optional[BaseException] = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if type(current).__name__ in {
            "LocalEntryNotFoundError",
            "LocalFilesOnlyError",
            "OfflineModeIsEnabled",
        }:
            return True
        message = str(current).casefold()
        if "local cache" in message and any(
            phrase in message
            for phrase in ("not found", "cannot find", "couldn't find", "no cached")
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


@contextlib.contextmanager
def _temporarily_enable_huggingface_downloads():
    environment = {
        key: os.environ.get(key)
        for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    }
    patched_attributes = []
    try:
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"
        for name, module in tuple(sys.modules.items()):
            if not (
                name.startswith("huggingface_hub")
                or name.startswith("transformers")
            ):
                continue
            for attribute in ("HF_HUB_OFFLINE", "_is_offline_mode"):
                value = getattr(module, attribute, None)
                if isinstance(value, bool):
                    patched_attributes.append((module, attribute, value))
                    setattr(module, attribute, False)
        yield
    finally:
        for module, attribute, value in reversed(patched_attributes):
            setattr(module, attribute, value)
        for key, value in environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def load_huggingface_model(loader: Callable[..., Any]) -> Any:
    """Load from cache first, retrying online only for an offline cache miss."""
    configure_huggingface_offline_defaults()
    offline = any(
        os.environ.get(key, "").strip().casefold() not in {"", "0", "false", "no"}
        for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    )
    with _hf_model_load_lock:
        if not offline:
            return loader(local_files_only=False)
        try:
            return loader(local_files_only=True)
        except Exception as exc:
            if not _is_huggingface_cache_miss(exc):
                raise
            logger.warning(
                "Hugging Face model is not cached locally; retrying online: %s",
                exc,
            )
            with _temporarily_enable_huggingface_downloads():
                return loader(local_files_only=False)


def register_native_dll_directories() -> None:
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return

    site_packages = set()
    for entry in [*site.getsitepackages(), *sys.path]:
        if entry:
            candidate = Path(entry)
            if candidate.name.lower() == "site-packages":
                site_packages.add(candidate)
    site_packages.add(Path(sys.prefix) / "Lib" / "site-packages")

    dll_directories = set()
    for base in site_packages:
        llama_lib = base / "llama_cpp" / "lib"
        if llama_lib.is_dir():
            dll_directories.add(llama_lib)
        nvidia_root = base / "nvidia"
        if nvidia_root.is_dir():
            dll_directories.update(
                path for path in nvidia_root.glob("*/bin") if path.is_dir()
            )

    with _dll_directory_lock:
        for dll_directory in sorted(dll_directories):
            key = os.path.normcase(str(dll_directory.resolve()))
            if key in _registered_dll_directories:
                continue
            try:
                handle = os.add_dll_directory(str(dll_directory))
            except OSError as exc:
                logger.warning(
                    "Could not register native DLL directory %s: %s",
                    dll_directory,
                    exc,
                )
                continue
            _dll_directory_handles.append(handle)
            _registered_dll_directories.add(key)


def prepare_native_runtime() -> None:
    configure_native_thread_defaults()
    configure_huggingface_offline_defaults()
    register_native_dll_directories()
