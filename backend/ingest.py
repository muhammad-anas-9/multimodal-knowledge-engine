"""Document parsing: page markdown from LlamaParse plus the figures to describe."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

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


@dataclass
class ParsedDocument:
    pages: list[Document] = field(default_factory=list)
    figures: list[Figure] = field(default_factory=list)

    @property
    def has_text(self) -> bool:
        return any(d.text.strip() for d in self.pages)


def make_parser() -> LlamaParse:
    kwargs = {"result_type": "markdown", "verbose": False, "show_progress": False}
    if PARSE_MODE:
        kwargs["parse_mode"] = PARSE_MODE
    return LlamaParse(**kwargs)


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

    if not vision.enabled():
        return parsed

    if suffix in IMAGE_SUFFIXES:
        # The upload itself is the image.
        parsed.figures.append(Figure(page=1, data=Path(path).read_bytes(), name=Path(path).name))
        return parsed

    for part in results:
        for page in part.pages:
            for image in page.images:
                if len(parsed.figures) >= vision.MAX_FIGURES_PER_DOCUMENT:
                    return parsed
                if _SCREENSHOT.search(image.name or ""):
                    continue
                if (
                    image.original_width
                    and image.original_height
                    and (image.original_width < vision.MIN_FIGURE_PX or image.original_height < vision.MIN_FIGURE_PX)
                ):
                    continue
                try:
                    data = await part.aget_image_data(image.name)
                except Exception:  # noqa: BLE001 - one missing image shouldn't fail the upload
                    logger.warning("Could not download figure %s", image.name, exc_info=True)
                    continue
                if vision.is_large_enough(data):
                    parsed.figures.append(Figure(page=page.page, data=data, name=image.name))
    return parsed
