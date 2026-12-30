"""Automatic model switching: when a chat model can't answer, try another one.

Groq's limits apply per model and are shared by every visitor, so one model can
be used up while the others still answer. A model that fails is skipped until it
should be free again, so the next question doesn't wait for the same error.
"""

from __future__ import annotations

import logging
import math
import os
import time
from typing import Any, Callable, Optional, Sequence, TypeVar

import openai

from security import settings

logger = logging.getLogger("rag_api.fallback")

T = TypeVar("T")

# Best first. ALLaM is left out on purpose: in testing it answered wrongly and
# without citations. Qwen comes last because it also reads uploaded images, and
# both uses share its daily limit.
FALLBACK_MODELS = tuple(
    m.strip()
    for m in os.getenv("FALLBACK_MODELS", "openai/gpt-oss-120b,openai/gpt-oss-20b,qwen/qwen3.8-27b").split(",")
    if m.strip()
)

_DEFAULT_WAIT = 60.0  # a rate limit without a usable Retry-After, or a timeout
_SERVER_ERROR_WAIT = 15.0
_GONE_WAIT = MAX_WAIT = 3600.0

# Model id -> time.monotonic() value when it's worth trying again.
_resume_at: dict[str, float] = {}


class AllModelsBusy(Exception):
    """No model can answer right now. ``retry_after`` is in seconds."""

    def __init__(self, retry_after: float):
        self.retry_after = max(1, math.ceil(retry_after))
        super().__init__(f"All models are busy for another {self.retry_after}s")

    @property
    def message(self) -> str:
        if self.retry_after < 60:
            wait = f"{self.retry_after} second{'' if self.retry_after == 1 else 's'}"
        else:
            minutes = math.ceil(self.retry_after / 60)
            wait = f"{minutes} minute{'' if minutes == 1 else 's'}"
        return f"All models are busy right now. Please try again in about {wait}."


def _options(model_id: str, fallbacks: Sequence[str]) -> list[str]:
    """The chosen model, then the fallbacks this server allows."""
    allowed = [m for m in fallbacks if m in settings.allowed_models]
    return list(dict.fromkeys([model_id, *allowed]))


def _wait(model_id: str) -> float:
    return max(0.0, _resume_at.get(model_id, 0.0) - time.monotonic())


def candidates(model_id: str, fallbacks: Sequence[str] = FALLBACK_MODELS) -> list[str]:
    """Models to try for this question, in order. Empty when all of them are busy."""
    return [m for m in _options(model_id, fallbacks) if not _wait(m)]


def _retry_after(exc: Any) -> float:
    try:
        seconds = float(exc.response.headers.get("retry-after"))
    except (AttributeError, TypeError, ValueError):
        return _DEFAULT_WAIT
    return seconds if math.isfinite(seconds) and seconds > 0 else _DEFAULT_WAIT


def should_switch(model_id: str, exc: Exception) -> bool:
    """Whether another model may succeed where this one failed. Remembers how long to skip it."""
    status = getattr(exc, "status_code", None)
    wait: Optional[float] = None
    switch = True
    if isinstance(exc, openai.RateLimitError):
        wait = _retry_after(exc)
    elif isinstance(exc, openai.APITimeoutError):
        # The visitor has already waited LLM_TIMEOUT_SECONDS, so only later questions switch.
        wait, switch = _DEFAULT_WAIT, False
    elif isinstance(exc, openai.InternalServerError) or status == 498:  # 498: over capacity
        wait = _SERVER_ERROR_WAIT
    elif status == 404 or (status == 400 and "decommissioned" in str(exc).lower()):
        wait = _GONE_WAIT
    elif isinstance(exc, openai.APIConnectionError) or status == 413:  # 413: too long for this model's limit
        pass
    elif isinstance(exc, openai.APIStatusError) or not isinstance(exc, openai.APIError):
        switch = False  # a bad key, a bad request or our own bug: another model won't help
    if wait is not None:
        _resume_at[model_id] = time.monotonic() + min(wait, MAX_WAIT)
    logger.warning("Model %s failed (%s, status=%s, skip_for=%s)", model_id, type(exc).__name__, status, wait)
    return switch


def give_up(model_id: str, last_error: Optional[Exception], fallbacks: Sequence[str] = FALLBACK_MODELS) -> Exception:
    """The error to raise once no candidate is left."""
    waits = [_wait(m) for m in _options(model_id, fallbacks)]
    if last_error is None or all(waits):
        return AllModelsBusy(min(waits))
    return last_error


def call(model_id: str, ask: Callable[[str], T], fallbacks: Sequence[str] = FALLBACK_MODELS) -> tuple[T, str]:
    """Run ``ask(model)`` with the chosen model, or the first other one that works.

    Returns the result and the model that produced it. Blocking.
    """
    error: Optional[Exception] = None
    for candidate in candidates(model_id, fallbacks):
        try:
            return ask(candidate), candidate
        except Exception as e:
            if not should_switch(candidate, e):
                raise
            error = e
    raise give_up(model_id, error, fallbacks) from error
