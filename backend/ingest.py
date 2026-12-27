"""Document parsing: page markdown from LlamaParse plus the figures to describe."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llama_index.core.schema import Document
from llama_parse import LlamaParse

import vision

logger = logging.getLogger("rag_api.ingest")

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
# Page screenshots LlamaParse adds next to real embedded images.
_SCREENSHOT = re.compile(r"page[-_](\d+)\.jpg$")
# Optional LlamaParse mode, e.g. parse_page_with_lvm to have charts and
# images transcribed by a vision model during parsing (more credits).
PARSE_MODE = os.getenv("LLAMAPARSE_PARSE_MODE", "").strip()


@dataclass
class Figure:
    page: int
    data: bytes
    name: str
    box: list[float] | None = None  # see _box


@dataclass
class ParsedDocument:
    pages: list[Document] = field(default_factory=list)
    figures: list[Figure] = field(default_factory=list)
    # Where each block of text sits on its page, for pages without selectable text (scans).
    regions: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    failed_figures: int = 0  # could not be downloaded from the parser
    extra_figures: int = 0  # beyond MAX_FIGURES_PER_DOCUMENT

    @property
    def has_text(self) -> bool:
        return any(d.text.strip() for d in self.pages)


def make_parser() -> LlamaParse:
    kwargs = {"result_type": "markdown", "verbose": False, "show_progress": False}
    if PARSE_MODE:
        kwargs["parse_mode"] = PARSE_MODE
    return LlamaParse(**kwargs)


def _box(page: Any, x: Any, y: Any, w: Any, h: Any) -> list[float] | None:
    """[left, top, width, height] as fractions of the page, or None if it doesn't fit the page."""
    try:
        width, height = float(page.width), float(page.height)
        box = [float(x) / width, float(y) / height, float(w) / width, float(h) / height]
    except (AttributeError, TypeError, ValueError, ZeroDivisionError):
        return None
    left, top, w, h = box
    if min(left, top) < -0.02 or w <= 0 or h <= 0 or left + w > 1.02 or top + h > 1.02:
        return None
    return [round(v, 4) for v in box]


def _image_box(page: Any, image: Any) -> list[float] | None:
    return _box(page, *(getattr(image, name, None) for name in ("x", "y", "width", "height")))


def page_regions(page: Any) -> list[dict[str, Any]]:
    """Text blocks of a parsed page with their position: [{"text", "box"}]."""
    regions = []
    for item in getattr(page, "items", None) or []:
        # Lines are more precise than whole paragraphs, but not always present.
        for part in getattr(item, "lines", None) or [item]:
            bbox = getattr(part, "bBox", None)
            text = getattr(part, "md", None) or getattr(part, "value", None) or getattr(part, "text", None)
            box = _box(page, bbox.x, bbox.y, bbox.w, bbox.h) if bbox else None
            if box and text and text.strip():
                regions.append({"text": text.strip(), "box": box})
    return regions


async def parse_document(path: str, suffix: str) -> ParsedDocument:
    """Parse a file into one Document per page, and collect its figures."""
    result = await make_parser().aparse(path)
    if isinstance(result, list):  # very large files can be split into parts
        results = result
    else:
        results = [result]

    parsed = ParsedDocument()
    for part in results:
        for page in part.pages:
            text = page.md if page.md is not None else (page.text or "")
            parsed.pages.append(Document(text=text, metadata={"page": page.page}))
            if suffix == ".pdf":
                regions = page_regions(page)
                if regions:
                    parsed.regions[page.page] = regions

    if not vision.enabled():
        return parsed

    if suffix in IMAGE_SUFFIXES:
        # The upload itself is the image.
        parsed.figures.append(Figure(page=1, data=Path(path).read_bytes(), name=Path(path).name))
        return parsed

    for part in results:
        for page in part.pages:
            for image in page.images:
                if _SCREENSHOT.search(image.name or ""):
                    continue
                if (
                    image.original_width
                    and image.original_height
                    and (image.original_width < vision.MIN_FIGURE_PX or image.original_height < vision.MIN_FIGURE_PX)
                ):
                    continue
                if len(parsed.figures) >= vision.MAX_FIGURES_PER_DOCUMENT:
                    parsed.extra_figures += 1
                    continue
                try:
                    data = await part.aget_image_data(image.name)
                except Exception:  # noqa: BLE001 - one missing image shouldn't fail the upload
                    logger.warning("Could not download figure %s", image.name, exc_info=True)
                    parsed.failed_figures += 1
                    continue
                if vision.is_large_enough(data):
                    parsed.figures.append(Figure(page=page.page, data=data, name=image.name, box=_image_box(page, image)))
    return parsed
