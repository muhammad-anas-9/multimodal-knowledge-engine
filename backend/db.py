"""App state that must survive restarts: token usage per device, indexed
documents, figure thumbnails, upload jobs and last activity.

- DATABASE_URL set: Postgres (Neon's free plan works). Use this on hosts whose
  disk is wiped on restart, such as Heroku.
- otherwise: a SQLite file at APP_DB_PATH, for local use or a persistent volume.

Queries are written once, in SQL that both databases accept.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol

from fastapi import HTTPException

logger = logging.getLogger("rag_api.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS devices (
    device_id   TEXT PRIMARY KEY,
    created_at  DOUBLE PRECISION NOT NULL,
    last_seen   DOUBLE PRECISION NOT NULL
);
CREATE TABLE IF NOT EXISTS daily_usage (
    device_id   TEXT NOT NULL,
    day         TEXT NOT NULL,         -- UTC date, YYYY-MM-DD
    tokens_used INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (device_id, day)
);
CREATE TABLE IF NOT EXISTS documents (
    device_id  TEXT NOT NULL,
    doc_id     TEXT NOT NULL,
    file_name  TEXT NOT NULL,
    sha256     TEXT NOT NULL,
    chunks     INTEGER NOT NULL DEFAULT 0,
    created_at DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (device_id, doc_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS documents_hash ON documents (device_id, sha256);
CREATE TABLE IF NOT EXISTS jobs (
    job_id     TEXT PRIMARY KEY,
    device_id  TEXT NOT NULL,
    file_name  TEXT NOT NULL,
    status     TEXT NOT NULL,          -- queued | processing | done | failed
    detail     TEXT,
    doc_id     TEXT,
    created_at DOUBLE PRECISION NOT NULL,
    updated_at DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_device ON jobs (device_id, created_at);
CREATE TABLE IF NOT EXISTS figures (
    device_id  TEXT NOT NULL,
    figure_id  TEXT NOT NULL,
    doc_id     TEXT NOT NULL,
    page       INTEGER,
    thumbnail  TEXT NOT NULL,          -- small JPEG data URL
    PRIMARY KEY (device_id, figure_id)
);
CREATE INDEX IF NOT EXISTS figures_doc ON figures (device_id, doc_id);
"""


@dataclass
class Document:
    doc_id: str
    file_name: str
    chunks: int
    created_at: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "file_name": self.file_name,
            "chunks": self.chunks,
            "created_at": self.created_at,
        }


class _Database(Protocol):
    def execute(self, sql: str, params: tuple = ()) -> int:
        """Run a statement and return the number of affected rows."""

    def query(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]: ...

    def close(self) -> None: ...


class _SQLite:
    def __init__(self, path: str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            if path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_SCHEMA)

    def execute(self, sql: str, params: tuple = ()) -> int:
        with self._lock:
            return self._conn.execute(sql, params).rowcount

    def query(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(row) for row in self._conn.execute(sql, params).fetchall()]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class _Postgres:
    def __init__(self, url: str):
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        self._pool = ConnectionPool(
            url,
            min_size=1,
            max_size=5,
            timeout=20,
            # Serverless Postgres closes idle connections when it scales to
            # zero, so test each one before use and replace it if it's dead.
            check=ConnectionPool.check_connection,
            kwargs={
                "autocommit": True,
                "row_factory": dict_row,
                "connect_timeout": 15,
                # Neon's pooled address (PgBouncer) can't rely on prepared statements.
                "prepare_threshold": None,
            },
            open=False,
        )
        self._pool.open(wait=True, timeout=30)
        with self._pool.connection() as conn:
            conn.execute(_SCHEMA)

    def execute(self, sql: str, params: tuple = ()) -> int:
        with self._pool.connection() as conn:
            return conn.execute(sql.replace("?", "%s"), params).rowcount

    def query(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        with self._pool.connection() as conn:
            return conn.execute(sql.replace("?", "%s"), params).fetchall()

    def close(self) -> None:
        self._pool.close()


def _today() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


class AppDB:
    """All methods block on the database, so call them from a worker thread."""

    def __init__(self, database: _Database, token_limit: int):
        self._db = database
        self.token_limit = token_limit
        self._exec = database.execute
        self._all = database.query

    def close(self) -> None:
        self._db.close()

    # -- devices and token budget ------------------------------------------

    def touch(self, device_id: str) -> None:
        now = time.time()
        self._exec(
            "INSERT INTO devices (device_id, created_at, last_seen) VALUES (?, ?, ?) "
            "ON CONFLICT(device_id) DO UPDATE SET last_seen = excluded.last_seen",
            (device_id, now, now),
        )

    def used(self, device_id: str) -> int:
        """Tokens used today (UTC)."""
        rows = self._all("SELECT tokens_used FROM daily_usage WHERE device_id = ? AND day = ?", (device_id, _today()))
        return int(rows[0]["tokens_used"]) if rows else 0

    def ensure_available(self, device_id: str) -> None:
        if self.used(device_id) >= self.token_limit:
            raise HTTPException(
                status_code=403,
                detail="You've reached today's demo token limit for this device. It resets at midnight UTC.",
            )

    def add(self, device_id: str, tokens: int) -> int:
        self._exec(
            "INSERT INTO daily_usage (device_id, day, tokens_used) VALUES (?, ?, ?) "
            "ON CONFLICT (device_id, day) DO UPDATE SET tokens_used = daily_usage.tokens_used + excluded.tokens_used",
            (device_id, _today(), max(int(tokens), 0)),
        )
        return self.used(device_id)

    def prune_usage(self) -> None:
        self._exec("DELETE FROM daily_usage WHERE day < ?", (_today(),))

    def stale_devices(self, older_than_seconds: float) -> list[str]:
        """Devices that have documents but haven't been seen for a while."""
        cutoff = time.time() - older_than_seconds
        rows = self._all(
            "SELECT DISTINCT d.device_id FROM documents d JOIN devices v ON v.device_id = d.device_id WHERE v.last_seen < ?",
            (cutoff,),
        )
        return [r["device_id"] for r in rows]

    # -- documents ---------------------------------------------------------

    def knowledge_base_count(self) -> int:
        rows = self._all("SELECT COUNT(DISTINCT device_id) AS n FROM documents")
        return int(rows[0]["n"])

    def has_documents(self, device_id: str) -> bool:
        return bool(self._all("SELECT 1 FROM documents WHERE device_id = ? LIMIT 1", (device_id,)))

    def document_count(self, device_id: str) -> int:
        rows = self._all("SELECT COUNT(*) AS n FROM documents WHERE device_id = ?", (device_id,))
        return int(rows[0]["n"])

    def find_by_hash(self, device_id: str, sha256: str) -> Optional[Document]:
        rows = self._all(
            "SELECT doc_id, file_name, chunks, created_at FROM documents WHERE device_id = ? AND sha256 = ?",
            (device_id, sha256),
        )
        return Document(**rows[0]) if rows else None

    def add_document(self, device_id: str, doc_id: str, file_name: str, sha256: str, chunks: int) -> bool:
        """Returns False if this device already has the same file."""
        added = self._exec(
            "INSERT INTO documents (device_id, doc_id, file_name, sha256, chunks, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
            (device_id, doc_id, file_name, sha256, chunks, time.time()),
        )
        return added == 1

    def list_documents(self, device_id: str) -> list[Document]:
        rows = self._all(
            "SELECT doc_id, file_name, chunks, created_at FROM documents WHERE device_id = ? ORDER BY created_at",
            (device_id,),
        )
        return [Document(**r) for r in rows]

    def get_document(self, device_id: str, doc_id: str) -> Optional[Document]:
        rows = self._all(
            "SELECT doc_id, file_name, chunks, created_at FROM documents WHERE device_id = ? AND doc_id = ?",
            (device_id, doc_id),
        )
        return Document(**rows[0]) if rows else None

    def delete_document(self, device_id: str, doc_id: str) -> None:
        self._exec("DELETE FROM documents WHERE device_id = ? AND doc_id = ?", (device_id, doc_id))
        self._exec("DELETE FROM figures WHERE device_id = ? AND doc_id = ?", (device_id, doc_id))

    def delete_documents(self, device_id: str) -> None:
        self._exec("DELETE FROM documents WHERE device_id = ?", (device_id,))
        self._exec("DELETE FROM figures WHERE device_id = ?", (device_id,))

    # -- figures -----------------------------------------------------------

    def add_figure(self, device_id: str, figure_id: str, doc_id: str, page: Optional[int], thumbnail: str) -> None:
        self._exec(
            "INSERT INTO figures (device_id, figure_id, doc_id, page, thumbnail) VALUES (?, ?, ?, ?, ?)",
            (device_id, figure_id, doc_id, page, thumbnail),
        )

    def figure_thumbnails(self, device_id: str, figure_ids: list[str]) -> dict[str, str]:
        if not figure_ids:
            return {}
        marks = ",".join("?" for _ in figure_ids)
        rows = self._all(
            f"SELECT figure_id, thumbnail FROM figures WHERE device_id = ? AND figure_id IN ({marks})",
            (device_id, *figure_ids),
        )
        return {r["figure_id"]: r["thumbnail"] for r in rows}

    # -- upload jobs -------------------------------------------------------

    def create_job(self, device_id: str, file_name: str) -> str:
        job_id = uuid.uuid4().hex
        now = time.time()
        self._exec(
            "INSERT INTO jobs (job_id, device_id, file_name, status, created_at, updated_at) VALUES (?, ?, ?, 'queued', ?, ?)",
            (job_id, device_id, file_name, now, now),
        )
        return job_id

    def update_job(self, job_id: str, status: str, detail: Optional[str] = None, doc_id: Optional[str] = None) -> None:
        self._exec(
            "UPDATE jobs SET status = ?, detail = ?, doc_id = COALESCE(?, doc_id), updated_at = ? WHERE job_id = ?",
            (status, detail, doc_id, time.time(), job_id),
        )

    def get_job(self, device_id: str, job_id: str) -> Optional[dict[str, Any]]:
        rows = self._all(
            "SELECT job_id, file_name, status, detail, doc_id FROM jobs WHERE job_id = ? AND device_id = ?",
            (job_id, device_id),
        )
        return rows[0] if rows else None

    def active_jobs(self, device_id: str) -> int:
        rows = self._all(
            "SELECT COUNT(*) AS n FROM jobs WHERE device_id = ? AND status IN ('queued', 'processing')",
            (device_id,),
        )
        return int(rows[0]["n"])

    def interrupted_jobs(self) -> list[dict[str, Any]]:
        """Jobs left running by a previous process. They can never finish."""
        return self._all("SELECT job_id, device_id, doc_id FROM jobs WHERE status IN ('queued', 'processing')")

    def prune_jobs(self, older_than_seconds: float) -> None:
        self._exec("DELETE FROM jobs WHERE updated_at < ?", (time.time() - older_than_seconds,))


def open_db(token_limit: int) -> AppDB:
    url = os.getenv("DATABASE_URL", "").strip()
    if url:
        logger.info("App database: Postgres")
        return AppDB(_Postgres(url), token_limit)
    path = os.getenv("APP_DB_PATH", "./data/app.db")
    logger.info("App database: SQLite at %s", path)
    return AppDB(_SQLite(path), token_limit)
