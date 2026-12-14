"""Security helpers for the RAG API: settings, device sessions, rate limiting,
token budgets and upload validation.

Kept free of heavy imports (LlamaIndex, FastEmbed, Qdrant) so it can be tested
on its own.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import secrets
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from fastapi import HTTPException, Request, UploadFile

logger = logging.getLogger("rag_api.security")


# ---------------------------------------------------------------------------
# Settings (all configurable through environment variables)
# ---------------------------------------------------------------------------

DEFAULT_ALLOWED_MODELS = (
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
    "allam-2-7b",
)

# File types LlamaParse handles well. Extend with ALLOWED_UPLOAD_EXTENSIONS.
DEFAULT_UPLOAD_EXTENSIONS = (
    ".pdf",
    ".docx",
    ".pptx",
    ".xlsx",
    ".csv",
    ".txt",
    ".md",
    ".html",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
)


def _csv_env(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.getenv(name)
    if not raw:
        return default
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Ignoring invalid integer for %s=%r, using %s", name, raw, default)
        return default


@dataclass(frozen=True)
class SecuritySettings:
    frontend_origins: tuple[str, ...]
    allowed_models: tuple[str, ...]
    default_model: str
    device_token_secret: bytes
    device_token_limit: int
    max_message_chars: int
    max_upload_bytes: int
    allowed_upload_extensions: tuple[str, ...]
    max_knowledge_bases: int
    trusted_proxy_hops: int
    rate_limit_default: str
    rate_limit_session: str
    rate_limit_chat: str
    rate_limit_chat_per_ip: str
    rate_limit_upload: str
    rate_limit_upload_per_ip: str
    rate_limit_clear: str

    @classmethod
    def from_env(cls) -> "SecuritySettings":
        secret = os.getenv("DEVICE_TOKEN_SECRET")
        if not secret:
            logger.warning(
                "DEVICE_TOKEN_SECRET is not set. Using a random secret, so every "
                "device session is invalidated when the server restarts."
            )
            secret = secrets.token_hex(32)

        allowed_models = _csv_env("ALLOWED_MODELS", DEFAULT_ALLOWED_MODELS)
        default_model = os.getenv("DEFAULT_MODEL", allowed_models[0])
        if default_model not in allowed_models:
            default_model = allowed_models[0]

        return cls(
            frontend_origins=_csv_env("FRONTEND_ORIGINS", ("http://localhost:3000",)),
            allowed_models=allowed_models,
            default_model=default_model,
            device_token_secret=secret.encode("utf-8"),
            device_token_limit=_int_env("DEVICE_TOKEN_LIMIT", 50_000),
            max_message_chars=_int_env("MAX_MESSAGE_CHARS", 4_000),
            max_upload_bytes=_int_env("MAX_UPLOAD_MB", 20) * 1024 * 1024,
            allowed_upload_extensions=tuple(
                ext.lower() if ext.startswith(".") else f".{ext.lower()}"
                for ext in _csv_env("ALLOWED_UPLOAD_EXTENSIONS", DEFAULT_UPLOAD_EXTENSIONS)
            ),
            max_knowledge_bases=_int_env("MAX_KNOWLEDGE_BASES", 200),
            trusted_proxy_hops=_int_env("TRUSTED_PROXY_HOPS", 0),
            rate_limit_default=os.getenv("RATE_LIMIT_DEFAULT", "120/minute"),
            rate_limit_session=os.getenv("RATE_LIMIT_SESSION", "5/hour;20/day"),
            rate_limit_chat=os.getenv("RATE_LIMIT_CHAT", "15/minute;300/day"),
            rate_limit_chat_per_ip=os.getenv("RATE_LIMIT_CHAT_PER_IP", "60/minute"),
            rate_limit_upload=os.getenv("RATE_LIMIT_UPLOAD", "5/hour;20/day"),
            rate_limit_upload_per_ip=os.getenv("RATE_LIMIT_UPLOAD_PER_IP", "30/day"),
            rate_limit_clear=os.getenv("RATE_LIMIT_CLEAR", "10/minute"),
        )


settings = SecuritySettings.from_env()


# ---------------------------------------------------------------------------
# Client identity: IP (for rate limits) and signed device sessions
# ---------------------------------------------------------------------------

DEVICE_ID_HEADER = "X-Device-Id"
DEVICE_TOKEN_HEADER = "X-Device-Token"


def client_ip(request: Request) -> str:
    """Best-effort client IP.

    Behind a platform proxy (Railway, Render, Heroku, Fly) every request comes
    from the proxy, so set TRUSTED_PROXY_HOPS to the number of proxies in front
    of the app (usually 1). We then read the address that the outermost trusted
    proxy appended to X-Forwarded-For, which the client cannot spoof.
    """
    hops = settings.trusted_proxy_hops
    if hops > 0:
        forwarded = request.headers.get("x-forwarded-for", "")
        parts = [p.strip() for p in forwarded.split(",") if p.strip()]
        if len(parts) >= hops:
            return parts[-hops]
    return request.client.host if request.client else "unknown"


def sign_device_id(device_id: str) -> str:
    return hmac.new(
        settings.device_token_secret, device_id.encode("utf-8"), hashlib.sha256
    ).hexdigest()


def issue_device_session() -> dict[str, str]:
    device_id = str(uuid.uuid4())
    return {"device_id": device_id, "device_token": sign_device_id(device_id)}


def _normalize_device_id(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    try:
        parsed = uuid.UUID(raw.strip())
    except (ValueError, AttributeError):
        return None
    if parsed.version != 4:
        return None
    return str(parsed)


def require_device(request: Request) -> str:
    """FastAPI dependency: return the caller's verified device id.

    The device id is only accepted together with the HMAC token the server
    issued for it, so a caller cannot read or delete another device's
    documents by guessing or copying its id alone.
    """
    device_id = _normalize_device_id(request.headers.get(DEVICE_ID_HEADER))
    token = request.headers.get(DEVICE_TOKEN_HEADER, "")
    if not device_id or not token or not hmac.compare_digest(sign_device_id(device_id), token):
        raise HTTPException(
            status_code=401,
            detail="Your session has expired. Please refresh the page.",
        )
    return device_id


def collection_name_for(device_id: str) -> str:
    """Qdrant collection for a verified device id."""
    return f"kb_{uuid.UUID(device_id).hex}"


def device_rate_key(request: Request) -> str:
    """Rate-limit key: the verified device id, falling back to client IP."""
    device_id = _normalize_device_id(request.headers.get(DEVICE_ID_HEADER))
    token = request.headers.get(DEVICE_TOKEN_HEADER, "")
    if device_id and token and hmac.compare_digest(sign_device_id(device_id), token):
        return f"device:{device_id}"
    return f"ip:{client_ip(request)}"


def ip_rate_key(request: Request) -> str:
    return f"ip:{client_ip(request)}"


# ---------------------------------------------------------------------------
# Model allowlist
# ---------------------------------------------------------------------------


def validate_model(model_id: str) -> str:
    if model_id not in settings.allowed_models:
        raise HTTPException(
            status_code=400,
            detail="That model isn't available. Please choose another model from the list.",
        )
    return model_id


# ---------------------------------------------------------------------------
# Server-side token budget (in memory; Phase 3 will persist it)
# ---------------------------------------------------------------------------


@dataclass
class TokenLedger:
    limit: int
    _used: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def used(self, device_id: str) -> int:
        with self._lock:
            return self._used.get(device_id, 0)

    def ensure_available(self, device_id: str) -> None:
        if self.used(device_id) >= self.limit:
            raise HTTPException(
                status_code=403,
                detail="You've reached the demo token limit for this device.",
            )

    def add(self, device_id: str, tokens: int) -> int:
        with self._lock:
            total = self._used.get(device_id, 0) + max(tokens, 0)
            self._used[device_id] = total
            return total


token_ledger = TokenLedger(limit=settings.device_token_limit)


# ---------------------------------------------------------------------------
# Upload validation
# ---------------------------------------------------------------------------

_CHUNK = 1024 * 1024

# Magic bytes for formats where a mismatch is a strong sign of a disguised file.
_MAGIC = {
    ".pdf": (b"%PDF-",),
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".webp": (b"RIFF",),
    ".docx": (b"PK\x03\x04",),
    ".pptx": (b"PK\x03\x04",),
    ".xlsx": (b"PK\x03\x04",),
}


def validate_upload_name(filename: Optional[str]) -> tuple[str, str]:
    """Return (safe display name, lowercase extension) or raise 400/415."""
    if not filename:
        raise HTTPException(status_code=400, detail="The uploaded file has no name.")
    safe_name = Path(filename).name[:200]
    suffix = Path(safe_name).suffix.lower()
    if suffix not in settings.allowed_upload_extensions:
        allowed = ", ".join(settings.allowed_upload_extensions)
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type. Allowed types: {allowed}.",
        )
    return safe_name, suffix


async def save_upload_with_limit(upload: UploadFile, suffix: str, destination) -> int:
    """Stream the upload into an open binary file, enforcing the size limit.

    Returns the number of bytes written. Raises 413 if the file is too big,
    400 if it's empty or its content doesn't match its extension.
    """
    limit = settings.max_upload_bytes
    total = 0
    head = b""
    while True:
        chunk = await upload.read(_CHUNK)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise HTTPException(
                status_code=413,
                detail=f"File is too large. The limit is {limit // (1024 * 1024)} MB.",
            )
        if len(head) < 16:
            head += chunk[: 16 - len(head)]
        destination.write(chunk)

    if total == 0:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    signatures = _MAGIC.get(suffix)
    if signatures and not any(head.startswith(sig) for sig in signatures):
        raise HTTPException(
            status_code=400,
            detail="The file's contents don't match its extension.",
        )
    return total


def reject_oversized_request(request: Request) -> None:
    """Fail fast on a declared Content-Length well over the upload limit."""
    declared = request.headers.get("content-length")
    if declared and declared.isdigit():
        # Allow some room for multipart framing and form fields.
        if int(declared) > settings.max_upload_bytes + 64 * 1024:
            raise HTTPException(
                status_code=413,
                detail=f"File is too large. The limit is {settings.max_upload_bytes // (1024 * 1024)} MB.",
            )


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]
