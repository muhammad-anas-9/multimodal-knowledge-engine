"""Image understanding: describe figures, charts and photos with a Groq vision
model so their content becomes searchable, and make small thumbnails to show
next to the answer.
"""

from __future__ import annotations

import base64
import io
import logging
import os
from dataclasses import dataclass
from functools import lru_cache

logger = logging.getLogger("rag_api.vision")

# Empty disables image understanding (figures are then skipped).
VISION_MODEL = os.getenv("VISION_MODEL", "qwen/qwen3.8-27b").strip()
MAX_FIGURES_PER_DOCUMENT = int(os.getenv("MAX_FIGURES_PER_DOCUMENT", "8"))
# Skip icons, logos and decorations smaller than this (pixels, either side).
MIN_FIGURE_PX = int(os.getenv("MIN_FIGURE_PX", "120"))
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
        max_retries=1,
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
