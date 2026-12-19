"""Database engine, session factory, and Alembic-backed bootstrap.

A single SQLite database file at ``data/tenderaudit.db`` (created on first
use, path configurable via ``TENDERAUDIT_DB`` env-var).  WAL mode (for
file-backed databases), foreign-key enforcement, and a five-second
busy-timeout are set on every new connection so short writer contention
between the API and the worker does not produce immediate errors.
"""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_DB_PATH = _REPO_ROOT / "data" / "tenderaudit.db"
_BASELINE_REVISION = "0acd3f20b35c"

_BASELINE_TABLES: dict[str, set[str]] = {
    "stored_files": {"id", "storage_key", "sha256", "byte_count", "media_type", "created_at"},
    "tender_packages": {
        "id", "title", "bid_reference", "language", "lifecycle_state",
        "latest_run_id", "created_at", "updated_at",
    },
    "package_documents": {
        "id", "package_id", "stored_file_id", "display_name", "relative_path",
        "archive_lineage", "role", "role_source", "included",
        "identity_warnings", "created_at", "updated_at",
    },
    "run_records": {
        "id", "package_id", "mode", "input_manifest", "status", "progress",
        "progress_message", "attempt_count", "error_detail", "result_path",
        "heartbeat_at", "started_at", "ended_at", "created_at", "language",
    },
    "checklist_items": {
        "id", "package_id", "run_id", "item_key", "label",
        "completed", "notes", "evidence_ref", "updated_at",
    },
}

_engine = None
_engine_url: Optional[str] = None
SessionLocal: sessionmaker | None = None


class Base(DeclarativeBase):
    pass


class DatabaseMigrationError(RuntimeError):
    """Raised when an existing database cannot be safely adopted or migrated."""


def resolve_db_path() -> Optional[Path]:
    """Return the configured filesystem DB path, or None for in-memory DBs."""
    raw = os.getenv("TENDERAUDIT_DB")
    if not raw:
        return _DEFAULT_DB_PATH
    stripped = raw.strip()
    if stripped == ":memory:" or stripped.startswith("file::memory:"):
        return None
    p = Path(stripped).expanduser()
    if not p.is_absolute():
        p = _REPO_ROOT / p
    return p


def get_database_url() -> str:
    """Return the SQLAlchemy URL for the configured database, creating parent dirs."""
    db_path = resolve_db_path()
    if db_path is None:
        raw = os.getenv("TENDERAUDIT_DB", ":memory:").strip()
        if raw.startswith("file::memory:"):
            return f"sqlite:///{raw}"
        return "sqlite:///:memory:"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{db_path.as_posix()}"


def _apply_pragmas(dbapi_conn, _connection_record, *, is_memory: bool = False):
    """Set pragmas that must be applied on every new connection."""
    if not is_memory:
        dbapi_conn.execute("PRAGMA journal_mode=WAL")
    dbapi_conn.execute("PRAGMA foreign_keys=ON")
    dbapi_conn.execute("PRAGMA busy_timeout=5000")


def get_engine():
    """Return the process-level SQLAlchemy engine, creating it on first call."""
    global _engine, _engine_url, SessionLocal
    url = get_database_url()
    if _engine is not None and _engine_url == url:
        return _engine

    if _engine is not None:
        _engine.dispose()

    is_memory = url == "sqlite:///:memory:" or "file::memory:" in url
    _engine = create_engine(
        url,
        connect_args={"check_same_thread": False},
        echo=os.getenv("TENDERAUDIT_SQL_ECHO", "0") == "1",
    )
    event.listen(
        _engine,
        "connect",
        lambda conn, rec: _apply_pragmas(conn, rec, is_memory=is_memory),
    )
    _engine_url = url
    SessionLocal = sessionmaker(bind=_engine, autocommit=False, autoflush=False)
    return _engine


def dispose_engine() -> None:
    """Dispose the process-level SQLAlchemy engine and clear SessionLocal."""
    global _engine, _engine_url, SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _engine_url = None
    SessionLocal = None


reset_engine = dispose_engine


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional context manager for short-lived DB operations."""
    if SessionLocal is None:
        get_engine()
    assert SessionLocal is not None
    session = SessionLocal()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_session() -> Iterator[Session]:
    """FastAPI dependency generator yielding a database session."""
    with session_scope() as session:
        yield session


def _backup_sqlite_file(db_path: Path) -> Path:
    """Create a consistent online backup of a file-backed SQLite database."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_path = db_path.with_name(f"{db_path.name}.bak-{stamp}")
    counter = 1
    while backup_path.exists():
        backup_path = db_path.with_name(f"{db_path.name}.bak-{stamp}-{counter}")
        counter += 1
    src = sqlite3.connect(str(db_path))
    dst = sqlite3.connect(str(backup_path))
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    return backup_path


def _is_compatible_baseline(inspector) -> tuple[bool, list[str]]:
    """Verify an unversioned SQLite DB matches the baseline schema."""
    existing_tables = set(inspector.get_table_names())
    missing_tables = set(_BASELINE_TABLES) - existing_tables
    if missing_tables:
        return False, [f"Missing baseline tables: {sorted(missing_tables)}"]

    issues: list[str] = []
    for table, required_cols in _BASELINE_TABLES.items():
        cols = {c["name"] for c in inspector.get_columns(table)}
        missing_cols = required_cols - cols
        if missing_cols:
            issues.append(f"Table '{table}' missing columns: {sorted(missing_cols)}")

    # Verify foreign keys exist and point to expected target tables
    expected_fks = {
        "package_documents": {"tender_packages", "stored_files"},
        "run_records": {"tender_packages"},
        "checklist_items": {"tender_packages", "run_records"},
    }
    for child_table, required_targets in expected_fks.items():
        fks = inspector.get_foreign_keys(child_table)
        targets = {fk.get("referred_table") for fk in fks}
        missing_targets = required_targets - targets
        if missing_targets:
            issues.append(
                f"Table '{child_table}' missing foreign key targets: {sorted(missing_targets)}"
            )

    # Verify required unique constraints / indexes
    pkg_doc_uqs = {uq.get("name") for uq in inspector.get_unique_constraints("package_documents")}
    pkg_doc_uq_cols = {tuple(uq.get("column_names", [])) for uq in inspector.get_unique_constraints("package_documents")}
    if "uq_package_file" not in pkg_doc_uqs and ("package_id", "stored_file_id") not in pkg_doc_uq_cols:
        issues.append("Table 'package_documents' missing unique constraint on (package_id, stored_file_id)")

    chk_uqs = {uq.get("name") for uq in inspector.get_unique_constraints("checklist_items")}
    chk_uq_cols = {tuple(uq.get("column_names", [])) for uq in inspector.get_unique_constraints("checklist_items")}
    if "uq_checklist_slot" not in chk_uqs and ("package_id", "run_id", "item_key") not in chk_uq_cols:
        issues.append("Table 'checklist_items' missing unique constraint on (package_id, run_id, item_key)")

    sf_indexes = {idx.get("name") for idx in inspector.get_indexes("stored_files")}
    if "ix_stored_files_sha256" not in sf_indexes:
        issues.append("Table 'stored_files' missing index 'ix_stored_files_sha256'")

    return len(issues) == 0, issues


def _alembic_config():
    from alembic.config import Config

    cfg = Config(str(_REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(_REPO_ROOT / "alembic"))
    cfg.set_main_option("sqlalchemy.url", get_database_url())
    return cfg


def bootstrap_database() -> str:
    """Safely initialize or migrate the database using Alembic.

    Returns a short status string describing the action taken:
      - ``"memory_initialized"``
      - ``"upgraded_fresh"``
      - ``"current"``
      - ``"upgraded"``
      - ``"adopted_and_upgraded"``
    """
    from . import models as _models  # noqa: F401 — registers ORM classes
    from alembic import command
    from alembic.script import ScriptDirectory

    db_path = resolve_db_path()
    engine = get_engine()

    if db_path is None:
        Base.metadata.create_all(engine)
        return "memory_initialized"

    inspector = inspect(engine)
    tables = set(inspector.get_table_names())

    cfg = _alembic_config()
    script = ScriptDirectory.from_config(cfg)
    head_rev = script.get_current_head()
    known_revs = {rev.revision for rev in script.walk_revisions()}

    if not tables:
        command.upgrade(cfg, "head")
        return "upgraded_fresh"

    if "alembic_version" in tables:
        with engine.connect() as conn:
            rows = conn.execute(text("SELECT version_num FROM alembic_version")).fetchall()
        if not rows:
            raise DatabaseMigrationError(
                f"Database at '{db_path}' has an empty alembic_version table. "
                "Inspect the schema and stamp or restore from backup before retrying."
            )
        current_rev = rows[0][0]
        if current_rev == head_rev:
            return "current"
        if current_rev not in known_revs:
            raise DatabaseMigrationError(
                f"Database at '{db_path}' has unknown Alembic revision '{current_rev}'. "
                "Refusing to modify an unrecognized database."
            )
        _backup_sqlite_file(db_path)
        command.upgrade(cfg, "head")
        return "upgraded"

    # Unversioned database with existing tables: verify against baseline before adopting
    compatible, issues = _is_compatible_baseline(inspector)
    if not compatible:
        raise DatabaseMigrationError(
            f"Database at '{db_path}' has an unknown or incompatible schema "
            f"({'; '.join(issues)}). Back up or move this file aside before restarting."
        )

    _backup_sqlite_file(db_path)
    command.stamp(cfg, _BASELINE_REVISION)
    command.upgrade(cfg, "head")
    return "adopted_and_upgraded"


def init_db() -> str:
    """Initialize or migrate the configured database safely."""
    return bootstrap_database()
