"""Meaning side of the search: multilingual-e5-small, which covers about 100
languages, so a German question can find an English passage and the reverse.

The model runs in one of two places, with the same weights:
- hosted: on Qdrant Cloud, which is free on every plan. Qdrant turns the text
  into a vector itself, so the API server never loads the model.
- local: on this machine with FastEmbed, for development, Docker and tests.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Sequence
from urllib.parse import urlparse

from qdrant_client import models

logger = logging.getLogger("rag_api.embeddings")

MODEL = "intfloat/multilingual-e5-small"
DIMENSIONS = 384
# Part of how this model was trained: leaving these out makes results worse.
QUERY_PREFIX, PASSAGE_PREFIX = "query: ", "passage: "

_LOCAL_MODEL = "Xenova/multilingual-e5-small"
_LOCAL_FILE = "onnx/model_quantized.onnx"


def use_hosted() -> bool:
    """EMBED_PROVIDER is auto (default), qdrant or local. Auto means hosted on Qdrant Cloud."""
    provider = os.getenv("EMBED_PROVIDER", "auto").strip().lower() or "auto"
    if provider != "auto":
        return provider == "qdrant"
    host = urlparse(os.getenv("QDRANT_URL", "").strip()).hostname or ""
    return host.endswith(".cloud.qdrant.io")


class HostedEmbedder:
    """Sends text along with each request; Qdrant Cloud embeds it."""

    def query(self, text: str) -> Any:
        return models.Document(text=QUERY_PREFIX + text, model=MODEL)

    def passages(self, texts: Sequence[str]) -> list[Any]:
        return [models.Document(text=PASSAGE_PREFIX + text, model=MODEL) for text in texts]


class LocalEmbedder:
    def __init__(self) -> None:
        # Imported here, because it takes memory the hosted setup doesn't need.
        from fastembed import TextEmbedding
        from fastembed.common.model_description import ModelSource, PoolingType

        if not any(m["model"] == _LOCAL_MODEL for m in TextEmbedding.list_supported_models()):
            TextEmbedding.add_custom_model(
                model=_LOCAL_MODEL,
                pooling=PoolingType.MEAN,
                normalization=True,
                sources=ModelSource(hf=_LOCAL_MODEL),
                dim=DIMENSIONS,
                model_file=_LOCAL_FILE,
            )
        # FASTEMBED_CACHE_PATH lets the Docker image ship the model pre-downloaded.
        self._model = TextEmbedding(_LOCAL_MODEL, cache_dir=os.getenv("FASTEMBED_CACHE_PATH") or None)

    def query(self, text: str) -> Any:
        return self._embed([QUERY_PREFIX + text])[0]

    def passages(self, texts: Sequence[str]) -> list[Any]:
        return self._embed([PASSAGE_PREFIX + text for text in texts])

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts, batch_size=8)]


def load() -> HostedEmbedder | LocalEmbedder:
    hosted = use_hosted()
    logger.info("Embedding model: %s (%s)", MODEL, "hosted by Qdrant Cloud" if hosted else "local")
    return HostedEmbedder() if hosted else LocalEmbedder()
