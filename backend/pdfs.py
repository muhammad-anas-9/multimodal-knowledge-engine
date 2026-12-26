"""Original PDFs, kept so a citation can open the page it came from.

The database holds the lasting copy, because hosts like Heroku wipe their disk.
A copy on local disk serves repeat views, which saves database traffic (Neon's
free plan has a monthly limit). Files are read and written in parts to keep
memory use low.

Callers must check that the document belongs to the device before ``fetch``.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Iterator, Optional

from db import AppDB

logger = logging.getLogger("rag_api.pdfs")

_MB = 1024 * 1024
_PART_BYTES = 512 * 1024

MAX_FILE_BYTES = int(float(os.getenv("MAX_STORED_PDF_MB", "20")) * _MB)
MAX_TOTAL_BYTES = int(float(os.getenv("PDF_STORAGE_MB", "400")) * _MB)
CACHE_BYTES = int(float(os.getenv("PDF_CACHE_MB", "200")) * _MB)
CACHE_DIR = Path(os.getenv("PDF_CACHE_DIR", "").strip() or Path(tempfile.gettempdir()) / "rag-pdf-cache")
RATE_LIMIT = os.getenv("RATE_LIMIT_PDF", "30/minute;200/day")

_save_lock = threading.Lock()
_cache_lock = threading.Lock()


def _parts(path: str) -> Iterator[bytes]:
    with open(path, "rb") as f:
        while data := f.read(_PART_BYTES):
            yield data


def save(app_db: AppDB, device_id: str, doc_id: str, path: str) -> bool:
    """Store a PDF, removing the oldest ones if space runs out. False if it's too large to keep."""
    size = os.path.getsize(path)
    if size > min(MAX_FILE_BYTES, MAX_TOTAL_BYTES):
        logger.info("Not keeping PDF of document %s: %s bytes is over the limit", doc_id, size)
        return False
    with _save_lock:
        while app_db.pdf_bytes_total() + size > MAX_TOTAL_BYTES:
            oldest = app_db.oldest_pdf()
            if not oldest:
                break
            app_db.delete_pdf(*oldest)
            forget(*oldest)
            logger.info("PDF storage is full; removed the oldest PDF")
        app_db.save_pdf(device_id, doc_id, size, _parts(path))
    return True


def fetch(app_db: AppDB, device_id: str, doc_id: str) -> Optional[Path]:
    """Path of a local copy of the PDF, or None if it isn't stored."""
    size = app_db.pdf_size(device_id, doc_id)
    if size is None:
        return None
    path = CACHE_DIR / device_id / f"{doc_id}.pdf"
    with _cache_lock:
        if path.is_file() and path.stat().st_size == size:
            os.utime(path)  # Recently used files stay longest.
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        with open(partial, "wb") as f:
            for data in app_db.pdf_parts(device_id, doc_id):
                f.write(data)
        if partial.stat().st_size != size:
            partial.unlink()
            logger.error("Stored PDF of document %s is incomplete", doc_id)
            return None
        partial.replace(path)
        _trim_cache(keep=path)
    return path


def forget(device_id: str, doc_id: Optional[str] = None) -> None:
    """Delete local copies of one document, or of everything the device has."""
    if doc_id:
        (CACHE_DIR / device_id / f"{doc_id}.pdf").unlink(missing_ok=True)
    else:
        shutil.rmtree(CACHE_DIR / device_id, ignore_errors=True)


def _trim_cache(keep: Path) -> None:
    files = sorted((p for p in CACHE_DIR.glob("*/*.pdf") if p != keep), key=lambda p: p.stat().st_mtime, reverse=True)
    total = keep.stat().st_size
    for path in files:
        total += path.stat().st_size
        if total > CACHE_BYTES:
            path.unlink(missing_ok=True)
