"""TenderAudit persistent storage layer.

Provides SQLite-backed durability for tender packages, documents, runs and
checklist items using SQLAlchemy 2 ORM and Alembic migrations.

Design decisions
----------------
* SQLite in WAL mode with a bounded busy-timeout is sufficient for one trusted
  local operator.  Multi-process or multi-user deployments would need a server
  database, but that is an explicit out-of-scope boundary documented in SETUP.md.
* All IDs are opaque UUID strings generated server-side.  No client-supplied
  names are ever used as storage keys.
* The existing in-memory ``jobs`` dict in ``api/main.py`` is preserved as a
  cache layer for backward-compat with the existing frontend polling contract.
  The DB is the authoritative source; on startup the worker re-hydrates
  queued/running rows.
* Write transactions are kept short.  OCR, model inference and file I/O all
  happen *outside* any open DB transaction.  Checkpoint rows are committed per
  file so a crash leaves a partial-but-readable run rather than no run at all.
* Currency amounts are stored as exact string representations (e.g. "5468000")
  alongside the original text so no precision is lost.
"""
from .database import get_engine, get_session, init_db  # noqa: F401
from .models import (  # noqa: F401
    TenderPackage,
    StoredFile,
    PackageDocument,
    RunRecord,
    ChecklistItem,
)
from .repository import (  # noqa: F401
    PackageRepo,
    DocumentRepo,
    RunRepo,
    ChecklistRepo,
)
