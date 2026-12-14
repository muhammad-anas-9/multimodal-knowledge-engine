"""Small SQLite store for app state that must survive restarts:
token usage per device, indexed documents, upload jobs and last activity.

SQLite is enough for a single API instance. Put APP_DB_PATH on a persistent
volume (Railway/Render/Fly volumes, or the docker-compose volume).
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
from typing import Any, Optional

from fastapi import HTTPException

logger = logging.getLogger("rag_api.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS devices (
    device_id   TEXT PRIMARY KEY,
    tokens_used INTEGER NOT NULL DEFAULT 0,
    created_at  REAL NOT NULL,
    last_seen   REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    device_id  TEXT NOT NULL,
    doc_id     TEXT NOT NULL,
    file_name  TEXT NOT NULL,
    sha256     TEXT NOT NULL,
    chunks     INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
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
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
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


class AppDB:
    def __init__(self, path: str, token_limit: int):
        self.path = path
        self.token_limit = token_limit
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            if path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_SCHEMA)

    def _exec(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, params)

    def _all(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    # -- devices and token budget ------------------------------------------

    def touch(self, device_id: str) -> None:
        now = time.time()
        self._exec(
            "INSERT INTO devices (device_id, created_at, last_seen) VALUES (?, ?, ?) "
            "ON CONFLICT(device_id) DO UPDATE SET last_seen = excluded.last_seen",
            (device_id, now, now),
        )

    def used(self, device_id: str) -> int:
        rows = self._all("SELECT tokens_used FROM devices WHERE device_id = ?", (device_id,))
        return int(rows[0]["tokens_used"]) if rows else 0

    def ensure_available(self, device_id: str) -> None:
        if self.used(device_id) >= self.token_limit:
            raise HTTPException(
                status_code=403,
                detail="You've reached the demo token limit for this device.",
            )

    def add(self, device_id: str, tokens: int) -> int:
        now = time.time()
        self._exec(
            "INSERT INTO devices (device_id, tokens_used, created_at, last_seen) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(device_id) DO UPDATE SET tokens_used = tokens_used + excluded.tokens_used, "
            "last_seen = excluded.last_seen",
            (device_id, max(int(tokens), 0), now, now),
        )
        return self.used(device_id)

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
        return Document(**dict(rows[0])) if rows else None

    def add_document(self, device_id: str, doc_id: str, file_name: str, sha256: str, chunks: int) -> None:
        self._exec(
            "INSERT OR REPLACE INTO documents (device_id, doc_id, file_name, sha256, chunks, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (device_id, doc_id, file_name, sha256, chunks, time.time()),
        )

    def list_documents(self, device_id: str) -> list[Document]:
        rows = self._all(
            "SELECT doc_id, file_name, chunks, created_at FROM documents WHERE device_id = ? ORDER BY created_at",
            (device_id,),
        )
        return [Document(**dict(r)) for r in rows]

    def get_document(self, device_id: str, doc_id: str) -> Optional[Document]:
        rows = self._all(
            "SELECT doc_id, file_name, chunks, created_at FROM documents WHERE device_id = ? AND doc_id = ?",
            (device_id, doc_id),
        )
        return Document(**dict(rows[0])) if rows else None

    def delete_document(self, device_id: str, doc_id: str) -> None:
        self._exec("DELETE FROM documents WHERE device_id = ? AND doc_id = ?", (device_id, doc_id))
        self._exec("DELETE FROM figures WHERE device_id = ? AND doc_id = ?", (device_id, doc_id))

    def delete_documents(self, device_id: str) -> None:
        self._exec("DELETE FROM documents WHERE device_id = ?", (device_id,))
        self._exec("DELETE FROM figures WHERE device_id = ?", (device_id,))

    # -- figures -----------------------------------------------------------

    def add_figure(self, device_id: str, figure_id: str, doc_id: str, page: Optional[int], thumbnail: str) -> None:
        self._exec(
            "INSERT OR REPLACE INTO figures (device_id, figure_id, doc_id, page, thumbnail) VALUES (?, ?, ?, ?, ?)",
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
        return dict(rows[0]) if rows else None

    def active_jobs(self, device_id: str) -> int:
        rows = self._all(
            "SELECT COUNT(*) AS n FROM jobs WHERE device_id = ? AND status IN ('queued', 'processing')",
            (device_id,),
        )
        return int(rows[0]["n"])

    def fail_interrupted_jobs(self) -> int:
        """Jobs left running by a previous process can never finish."""
        cur = self._exec(
            "UPDATE jobs SET status = 'failed', detail = 'The server restarted. Please upload the file again.', "
            "updated_at = ? WHERE status IN ('queued', 'processing')",
            (time.time(),),
        )
        return cur.rowcount

    def prune_jobs(self, older_than_seconds: float) -> None:
        self._exec("DELETE FROM jobs WHERE updated_at < ?", (time.time() - older_than_seconds,))


def open_db(token_limit: int) -> AppDB:
    path = os.getenv("APP_DB_PATH", "./data/app.db")
    logger.info("App database at %s", path)
    return AppDB(path, token_limit)
