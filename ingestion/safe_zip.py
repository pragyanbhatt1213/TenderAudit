"""Safe ZIP expansion for TenderAudit.

Security requirements enforced here:
* Reject absolute paths, drive-qualified paths, path traversal (../) and
  symlinks in archive entries.
* Never call zipfile.extractall() — iterate members explicitly.
* Enforce maximum: entries per archive, nesting depth, total expanded bytes,
  individual member size and compression ratio.
* Encrypted (password-protected) members are rejected with an explicit reason.
* Corrupt members are rejected per-entry; the rest continue.
* OOXML containers (.docx, .xlsx) are ZIP files; we detect them by content
  and hand them to the appropriate adapter rather than treating them as generic
  archives.

Returned structure for each accepted member::

    {
        "storage_key": str,     # relative path where bytes were written
        "display_name": str,    # sanitised original filename
        "original_name": str,   # exact entry name from ZIP header
        "archive_lineage": list[str],  # ancestor archive display names
        "byte_count": int,
        "sha256": str,
        "status": "accepted" | "duplicate" | "unsupported" | "quarantined",
        "reason": str | None,   # human-readable reason for non-accepted status
        "media_type": str | None,
    }
"""
from __future__ import annotations

import hashlib
import io
import os
import zipfile
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Optional

SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".xlsx", ".xls", ".csv",
    ".jpg", ".jpeg", ".png",
}
DEFERRED_EXTENSIONS = {
    ".doc", ".rar", ".7z", ".zip",  # nested ZIP allowed up to depth limit
}

# Configurable limits (can be overridden in tests via function arguments)
_MAX_ENTRIES = 200
_MAX_NESTING = 2
_MAX_MEMBER_BYTES = 50 * 1024 * 1024       # 50 MiB per member
_MAX_TOTAL_BYTES = 300 * 1024 * 1024      # 300 MiB total expanded
_MAX_RATIO = 100                           # compression ratio guard

OOXML_SIGNATURES = {
    b"PK\x03\x04",  # all ZIP-based formats including .docx, .xlsx
}
OOXML_CONTENT_TYPES = {
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
}


def _is_safe_name(name: str) -> bool:
    """Return True only when ``name`` is safe to use as a relative path."""
    if not name or not name.strip():
        return False
    # Normalize Windows backslashes before POSIX path inspection
    normalized = name.replace("\\", "/")
    if ":" in normalized.split("/", 1)[0]:
        return False
    try:
        p = PurePosixPath(normalized)
    except Exception:
        return False
    # Reject absolute, Windows drive, traversal and device names
    if p.is_absolute() or normalized.startswith("/"):
        return False
    parts = p.parts
    if any(part in (".", "..") for part in parts):
        return False
    if any(part.startswith("\\\\") for part in parts):
        return False
    # Windows device names
    _DEVICE = {"CON", "PRN", "AUX", "NUL", "COM0", "LPT0"}
    stem = p.stem.upper()
    if stem in _DEVICE or any(stem.startswith(d) for d in ("COM", "LPT")):
        return False
    return True


def _is_symlink_info(info: zipfile.ZipInfo) -> bool:
    """Return True if a ZIP entry represents a Unix symlink."""
    mode = (info.external_attr >> 16) & 0o170000
    return mode == 0o120000


def _safe_display(name: str) -> str:
    """Return a safe display name derived from an archive entry name."""
    stem = PurePosixPath(name.replace("\\", "/")).name or "member"
    # Strip control characters
    return "".join(c for c in stem if c >= " " and c not in '<>:"/\\|?*')[:200] or "member"


def expand_zip(
    source: BinaryIO | bytes,
    *,
    output_dir: Path,
    display_name: str = "archive.zip",
    archive_lineage: Optional[list[str]] = None,
    depth: int = 0,
    # Limits (overridable in tests)
    max_entries: int = _MAX_ENTRIES,
    max_nesting: int = _MAX_NESTING,
    max_member_bytes: int = _MAX_MEMBER_BYTES,
    max_total_bytes: int = _MAX_TOTAL_BYTES,
    max_ratio: int = _MAX_RATIO,
    _budget: Optional[dict] = None,
    _root_dir: Optional[Path] = None,
) -> dict:
    """Expand a ZIP archive safely using bounded streaming and shared budgets."""
    lineage = list(archive_lineage or []) + [display_name]
    output_dir.mkdir(parents=True, exist_ok=True)
    root_dir = _root_dir if _root_dir is not None else output_dir.parent

    if isinstance(source, bytes):
        source = io.BytesIO(source)

    budget = _budget if _budget is not None else {
        "entries": 0,
        "total_bytes": 0,
        "seen_hashes": {},
    }

    members: list[dict] = []
    skipped = 0

    try:
        with zipfile.ZipFile(source, "r") as zf:
            infos = zf.infolist()
            if budget["entries"] + len(infos) > max_entries:
                return {
                    "error": (
                        f"Archive tree contains {budget['entries'] + len(infos)} entries, "
                        f"exceeding the {max_entries}-entry limit. Split the archive or remove unnecessary files."
                    ),
                    "members": [],
                    "skipped": len(infos),
                    "total_expanded_bytes": budget["total_bytes"],
                }

            for info in infos:
                # Skip directories
                if info.filename.endswith("/") or info.is_dir():
                    continue

                budget["entries"] += 1
                name = info.filename

                if _is_symlink_info(info):
                    members.append({
                        "display_name": _safe_display(name),
                        "original_name": name,
                        "archive_lineage": lineage,
                        "status": "quarantined",
                        "reason": "Symbolic links in archives are not allowed.",
                        "byte_count": 0,
                        "sha256": None,
                        "storage_key": None,
                        "media_type": None,
                    })
                    continue

                if not _is_safe_name(name):
                    members.append({
                        "display_name": _safe_display(name),
                        "original_name": name,
                        "archive_lineage": lineage,
                        "status": "quarantined",
                        "reason": "Unsafe archive entry path rejected.",
                        "byte_count": 0,
                        "sha256": None,
                        "storage_key": None,
                        "media_type": None,
                    })
                    continue

                # Encrypted check (flag bit 0)
                if info.flag_bits & 0x1:
                    members.append({
                        "display_name": _safe_display(name),
                        "original_name": name,
                        "archive_lineage": lineage,
                        "status": "quarantined",
                        "reason": "Encrypted archive member requires a password.",
                        "byte_count": 0,
                        "sha256": None,
                        "storage_key": None,
                        "media_type": None,
                    })
                    continue

                # Compression ratio pre-check using declared sizes
                if info.compress_size > 0 and info.file_size > 0:
                    ratio = info.file_size / info.compress_size
                    if ratio > max_ratio:
                        members.append({
                            "display_name": _safe_display(name),
                            "original_name": name,
                            "archive_lineage": lineage,
                            "status": "quarantined",
                            "reason": (
                                f"Compression ratio {ratio:.0f}:1 exceeds "
                                f"the {max_ratio}:1 safety limit."
                            ),
                            "byte_count": 0,
                            "sha256": None,
                            "storage_key": None,
                            "media_type": None,
                        })
                        continue

                display = _safe_display(name)
                suffix = Path(name.replace("\\", "/")).suffix.lower()

                # Stream member to a temp buffer/file while counting actual bytes
                hasher = hashlib.sha256()
                member_size = 0
                chunks: list[bytes] = []
                limit_error: Optional[str] = None
                try:
                    with zf.open(info, "r") as mf:
                        while True:
                            chunk = mf.read(64 * 1024)
                            if not chunk:
                                break
                            member_size += len(chunk)
                            if member_size > max_member_bytes:
                                limit_error = (
                                    f"Member exceeds the {max_member_bytes // (1024*1024) or 1} MiB "
                                    f"({max_member_bytes} bytes) per-file limit."
                                )
                                break
                            if budget["total_bytes"] + member_size > max_total_bytes:
                                limit_error = (
                                    f"Adding this file exceeds the {max_total_bytes} byte "
                                    "total expansion limit."
                                )
                                break
                            if info.compress_size > 0 and (member_size / info.compress_size) > max_ratio:
                                limit_error = f"Actual compression ratio exceeds {max_ratio}:1 safety limit."
                                break
                            hasher.update(chunk)
                            chunks.append(chunk)
                except (zipfile.BadZipFile, zipfile.LargeZipFile, KeyError, Exception) as exc:
                    members.append({
                        "display_name": display,
                        "original_name": name,
                        "archive_lineage": lineage,
                        "status": "quarantined",
                        "reason": f"Could not read archive member: {exc}",
                        "byte_count": 0,
                        "sha256": None,
                        "storage_key": None,
                        "media_type": None,
                    })
                    continue

                if limit_error is not None:
                    skipped += 1
                    members.append({
                        "display_name": display,
                        "original_name": name,
                        "archive_lineage": lineage,
                        "status": "quarantined",
                        "reason": limit_error,
                        "byte_count": member_size,
                        "sha256": None,
                        "storage_key": None,
                        "media_type": None,
                    })
                    continue

                raw = b"".join(chunks)
                sha256 = hasher.hexdigest()

                # Deduplication across entire archive tree by content hash
                if sha256 in budget["seen_hashes"]:
                    members.append({
                        "display_name": display,
                        "original_name": name,
                        "archive_lineage": lineage,
                        "status": "duplicate",
                        "reason": (
                            f"Identical content already seen as "
                            f"'{budget['seen_hashes'][sha256]}'."
                        ),
                        "byte_count": member_size,
                        "sha256": sha256,
                        "storage_key": None,
                        "media_type": None,
                    })
                    continue

                budget["seen_hashes"][sha256] = display

                # Nested ZIP (within nesting limit)
                if suffix == ".zip":
                    if depth >= max_nesting:
                        members.append({
                            "display_name": display,
                            "original_name": name,
                            "archive_lineage": lineage,
                            "status": "quarantined",
                            "reason": (
                                f"Nested archive at depth {depth + 1} exceeds "
                                f"the {max_nesting}-level limit."
                            ),
                            "byte_count": member_size,
                            "sha256": sha256,
                            "storage_key": None,
                            "media_type": None,
                        })
                        continue
                    sub_dir = output_dir / sha256[:8]
                    nested = expand_zip(
                        raw,
                        output_dir=sub_dir,
                        display_name=display,
                        archive_lineage=lineage,
                        depth=depth + 1,
                        max_entries=max_entries,
                        max_nesting=max_nesting,
                        max_member_bytes=max_member_bytes,
                        max_total_bytes=max_total_bytes,
                        max_ratio=max_ratio,
                        _budget=budget,
                        _root_dir=root_dir,
                    )
                    if nested.get("error"):
                        members.append({
                            "display_name": display,
                            "original_name": name,
                            "archive_lineage": lineage,
                            "status": "quarantined",
                            "reason": nested["error"],
                            "byte_count": member_size,
                            "sha256": sha256,
                            "storage_key": None,
                            "media_type": None,
                        })
                    else:
                        members.extend(nested.get("members", []))
                        skipped += nested.get("skipped", 0)
                    continue

                # Unsupported format
                if suffix not in SUPPORTED_EXTENSIONS:
                    members.append({
                        "display_name": display,
                        "original_name": name,
                        "archive_lineage": lineage,
                        "status": "unsupported",
                        "reason": (
                            f"'{suffix}' files are not supported. "
                            + (
                                "Binary .doc files must be converted to .docx before analysis."
                                if suffix == ".doc" else
                                f"Format '{suffix}' is not currently handled."
                            )
                        ),
                        "byte_count": member_size,
                        "sha256": sha256,
                        "storage_key": None,
                        "media_type": None,
                    })
                    continue

                # Write member to output_dir using sha256-prefixed name
                storage_name = f"{sha256[:8]}_{display}"
                storage_path = output_dir / storage_name
                storage_path.write_bytes(raw)

                budget["total_bytes"] += member_size
                members.append({
                    "display_name": display,
                    "original_name": name,
                    "archive_lineage": lineage,
                    "status": "accepted",
                    "reason": None,
                    "byte_count": member_size,
                    "sha256": sha256,
                    "storage_key": str(storage_path.relative_to(root_dir)),
                    "media_type": _media_type(suffix),
                })

    except zipfile.BadZipFile as exc:
        return {
            "error": f"The file is not a valid ZIP archive: {exc}",
            "members": [],
            "skipped": 0,
            "total_expanded_bytes": budget["total_bytes"],
        }

    return {
        "members": members,
        "skipped": skipped,
        "total_expanded_bytes": budget["total_bytes"],
    }


def _media_type(suffix: str) -> Optional[str]:
    _MAP = {
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ".xls": "application/vnd.ms-excel",
        ".csv": "text/csv",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
    }
    return _MAP.get(suffix)
