"""Voice questions: turn a short recording into text with Whisper on Groq.

The defaults stay inside Groq's free plan, whose limits are shared by everyone
using the same Groq organization. When an allowance runs out, only voice stops:
callers get a clear 429 and typing keeps working.
"""

from __future__ import annotations

import logging
import math
import os
import time
from functools import lru_cache
from typing import Any, Optional

from fastapi import HTTPException
from limits import parse_many

logger = logging.getLogger("rag_api.voice")

# Empty disables voice questions (the mic button is then hidden).
VOICE_MODEL = os.getenv("VOICE_MODEL", "whisper-large-v3-turbo").strip()
# The browser stops recording at this length. The server can't trust that, so
# MAX_AUDIO_BYTES bounds the upload too (a minute of AAC at 128 kbit/s is ~1 MB).
MAX_SECONDS = int(os.getenv("VOICE_MAX_SECONDS", "60"))
MAX_AUDIO_BYTES = 2 * 1024 * 1024

# Groq's published Whisper limits: 10 requests/minute, 100/day, 1,800 audio
# seconds/hour and 7,200/day. At 60 seconds a clip, these stay below all four.
_APP_LIMITS = parse_many(os.getenv("RATE_LIMIT_VOICE_TOTAL", "9/minute;29/hour;90/day"))
_DEVICE_LIMITS = parse_many(os.getenv("RATE_LIMIT_VOICE", "5/minute;20/day"))
_IP_LIMITS = parse_many(os.getenv("RATE_LIMIT_VOICE_PER_IP", "40/day"))

_TYPE_INSTEAD = "You can still type your question."
_UNREADABLE = f"We couldn't read that recording. Please try again. {_TYPE_INSTEAD}"
_UPSTREAM = f"Voice isn't working right now. {_TYPE_INSTEAD}"


def enabled() -> bool:
    return bool(VOICE_MODEL)


def _wait_text(seconds: int) -> str:
    if seconds < 90:
        return "in about a minute"
    if seconds < 90 * 60:
        return f"in about {math.ceil(seconds / 60)} minutes"
    return f"in about {math.ceil(seconds / 3600)} hours"


def _limit_error(reason: str, retry_after: float) -> HTTPException:
    seconds = max(1, math.ceil(retry_after))
    return HTTPException(
        status_code=429,
        detail=f"{reason} Try voice again {_wait_text(seconds)}. {_TYPE_INSTEAD}",
        headers={"Retry-After": str(seconds)},
    )


def spend_allowance(rate_limiter: Any, device_key: str, ip_key: str) -> None:
    """Count one clip against every voice limit, or raise 429 and count nothing."""
    own, shared = "You've used your free voice questions for now.", "The app's free voice allowance is used up for now."
    checks = [(limit, f"voice:{device_key}", own) for limit in _DEVICE_LIMITS]
    checks += [(limit, f"voice:{ip_key}", own) for limit in _IP_LIMITS]
    checks += [(limit, "voice:app", shared) for limit in _APP_LIMITS]
    blocked = [
        (rate_limiter.get_window_stats(limit, key).reset_time - time.time(), reason)
        for limit, key, reason in checks
        if not rate_limiter.test(limit, key)
    ]
    if blocked:
        wait, reason = max(blocked)
        raise _limit_error(reason, wait)
    for limit, key, _ in checks:
        rate_limiter.hit(limit, key)


def audio_type(data: bytes) -> tuple[str, str]:
    """(file name, MIME type) from the content; browsers record WebM, MP4 or Ogg."""
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return "voice.webm", "audio/webm"
    if data[4:8] == b"ftyp":
        return "voice.mp4", "audio/mp4"
    if data.startswith(b"OggS"):
        return "voice.ogg", "audio/ogg"
    raise HTTPException(status_code=415, detail=_UNREADABLE)


@lru_cache(maxsize=1)
def _client():
    from openai import OpenAI

    return OpenAI(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
        timeout=30,
        # A retry would spend the free allowance twice.
        max_retries=0,
    )


def _is_silence(segment: Any) -> bool:
    """Whisper invents phrases like "Thank you." for silence; use its own cutoffs."""
    return (getattr(segment, "no_speech_prob", None) or 0) > 0.6 and (getattr(segment, "avg_logprob", None) or 0) < -1


def _retry_after(exc: Any) -> float:
    try:
        return float(exc.response.headers.get("retry-after"))
    except (AttributeError, TypeError, ValueError):
        return 60


def transcribe(data: bytes) -> str:
    """Blocking call to Whisper. Run it in a worker thread. Empty text means no speech."""
    import openai

    name, mime = audio_type(data)
    try:
        result = _client().audio.transcriptions.create(
            model=VOICE_MODEL, file=(name, data, mime), response_format="verbose_json", temperature=0
        )
    except openai.RateLimitError as e:
        logger.warning("Groq voice limit reached: %s", e)
        raise _limit_error("The app's free voice allowance is used up for now.", _retry_after(e)) from e
    except openai.BadRequestError as e:
        logger.warning("Groq rejected a recording: %s", e)
        raise HTTPException(status_code=400, detail=_UNREADABLE) from e
    except openai.OpenAIError as e:
        logger.exception("Transcription failed")
        raise HTTPException(status_code=502, detail=_UPSTREAM) from e

    segments: Optional[list] = getattr(result, "segments", None)
    if segments:
        return "".join(s.text for s in segments if not _is_silence(s)).strip()
    return (result.text or "").strip()
