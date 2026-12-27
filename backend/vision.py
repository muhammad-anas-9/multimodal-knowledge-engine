"""Image understanding: describe figures, charts and photos with a Groq vision
model so their content becomes searchable, and make small thumbnails to show
next to the answer.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import math
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Awaitable, Callable, Optional

from starlette.concurrency import run_in_threadpool

logger = logging.getLogger("rag_api.vision")

# Empty disables image understanding (figures are then skipped).
VISION_MODEL = os.getenv("VISION_MODEL", "qwen/qwen3.8-27b").strip()
MAX_FIGURES_PER_DOCUMENT = int(os.getenv("MAX_FIGURES_PER_DOCUMENT", "8"))
# Skip icons, logos and decorations smaller than this (pixels, either side).
MIN_FIGURE_PX = int(os.getenv("MIN_FIGURE_PX", "120"))
# Groq's free plan allows about four images a minute, shared by the whole app.
# When it says to wait, one document waits up to this long in total. Keep it well
# below the 10 minutes the browser waits for an upload.
MAX_WAIT_SECONDS = float(os.getenv("VISION_MAX_WAIT_SECONDS", "300"))
_DEFAULT_RETRY_SECONDS = 20.0
_MODEL_INPUT_PX = 1024
_THUMBNAIL_PX = 360

PROMPT = """\
Describe this image so it can be found by search and used to answer questions.
- Say what kind of image it is (chart, diagram, table, photo, screenshot, scan...).
- Transcribe all readable text, labels and numbers exactly.
- For charts: give the title, axes, units, series and the key values and trends.
- For diagrams: describe the parts and how they connect.
Write plain prose and lists only. Do not speculate beyond what is visible."""


@dataclass
class ImageDescription:
    text: str
    tokens: int


class VisionBusy(Exception):
    """The rate limit won't clear before the caller's deadline."""


def enabled() -> bool:
    return bool(VISION_MODEL)


def _open(data: bytes):
    from PIL import Image

    image = Image.open(io.BytesIO(data))
    image.load()
    if image.mode not in ("RGB", "L"):
        background = Image.new("RGB", image.size, "white")
        rgba = image.convert("RGBA")
        background.paste(rgba, mask=rgba.split()[-1])
        image = background
    return image.convert("RGB")


def _jpeg(image, max_px: int, quality: int) -> bytes:
    copy = image.copy()
    copy.thumbnail((max_px, max_px))
    out = io.BytesIO()
    copy.save(out, format="JPEG", quality=quality)
    return out.getvalue()


def is_large_enough(data: bytes) -> bool:
    try:
        width, height = _open(data).size
    except Exception:  # noqa: BLE001 - unreadable images are skipped
        return False
    return width >= MIN_FIGURE_PX and height >= MIN_FIGURE_PX


def thumbnail_data_url(data: bytes) -> str:
    """Small JPEG as a data URL (roughly 10-30 KB) to show beside sources."""
    jpeg = _jpeg(_open(data), _THUMBNAIL_PX, 70)
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")


@lru_cache(maxsize=1)
def _client():
    from openai import OpenAI

    return OpenAI(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
        timeout=60,
        max_retries=0,  # describe_with_retry handles it
    )


def describe(data: bytes) -> ImageDescription:
    """Blocking call to the vision model. Run it in a worker thread."""
    jpeg = _jpeg(_open(data), _MODEL_INPUT_PX, 85)
    url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    response = _client().chat.completions.create(
        model=VISION_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": url}},
                ],
            }
        ],
        temperature=0.1,
        max_tokens=700,
    )
    text = (response.choices[0].message.content or "").strip()
    # Some models wrap reasoning in <think> tags; keep only the description.
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    usage = getattr(response, "usage", None)
    tokens = getattr(usage, "total_tokens", None) or 2048 + len(text) // 4
    return ImageDescription(text=text, tokens=int(tokens))


# Set when Groq says to wait. Shared, so parallel uploads all pause.
_resume_at = 0.0


def _retry_after(exc: Any) -> float:
    try:
        seconds = float(exc.response.headers.get("retry-after"))
    except (AttributeError, TypeError, ValueError):
        return _DEFAULT_RETRY_SECONDS
    return max(seconds, 0.0) if math.isfinite(seconds) else _DEFAULT_RETRY_SECONDS


async def describe_with_retry(
    data: bytes, give_up_at: float, on_wait: Optional[Callable[[], Awaitable[None]]] = None
) -> ImageDescription:
    """describe(), waiting for the rate limit to clear and retrying one connection or server error.

    ``give_up_at`` is a time.monotonic() value. Raises VisionBusy when the wait would pass it.
    """
    import openai

    global _resume_at
    retried = False
    while True:
        wait = _resume_at - time.monotonic()
        if wait > 0:
            if _resume_at > give_up_at:
                raise VisionBusy
            if on_wait:
                await on_wait()
            await asyncio.sleep(wait)
            continue  # another upload may have extended the pause
        try:
            return await run_in_threadpool(describe, data)
        except openai.RateLimitError as e:
            seconds = _retry_after(e) + 1
            logger.info("Vision rate limit reached; retry in %.0fs", seconds)
            now = time.monotonic()
            # Capped, so that a long daily limit is still checked again by later uploads.
            _resume_at = max(_resume_at, now + min(seconds, 60))
            if now + seconds > give_up_at:
                raise VisionBusy from e
        except (openai.APIConnectionError, openai.InternalServerError):
            if retried:
                raise
            retried = True
            await asyncio.sleep(2)
