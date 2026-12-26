"""Vector storage: one Qdrant collection shared by all devices, isolated by a
``device_id`` payload filter on every read and delete.

Connection, in order of preference:
- QDRANT_URL (+ QDRANT_API_KEY): a Qdrant server or Qdrant Cloud. Recommended.
- QDRANT_PATH: Qdrant's embedded on-disk mode. Persists if the disk does.
- neither: in-memory, for local experiments only (lost on restart).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

from qdrant_client import QdrantClient, models

logger = logging.getLogger("rag_api.store")

COLLECTION = os.getenv("QDRANT_COLLECTION", "rag_chunks")
DEVICE_KEY = "device_id"
# LlamaIndex already writes its own "doc_id" into the payload, so use a distinct key.
DOC_KEY = "kb_doc_id"


def connect() -> tuple[QdrantClient, str]:
    url = os.getenv("QDRANT_URL", "").strip()
    path = os.getenv("QDRANT_PATH", "").strip()
    if url == ":memory:" or (not url and not path):
        if not url:
            logger.warning("QDRANT_URL is not set: using in-memory Qdrant. All documents are lost on restart.")
        return QdrantClient(location=":memory:"), "memory"
    if url:
        return QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY") or None, timeout=30), "server"
    return QdrantClient(path=path), "local"


def ensure_collection(client: QdrantClient, mode: str, vector_size: int = 384) -> None:
    """Create the shared collection plus keyword indexes for the per-device filter."""
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
        )
        logger.info("Created Qdrant collection %s", COLLECTION)
    if mode != "server":
        return  # Payload indexes have no effect in embedded/in-memory mode.
    for key in (DEVICE_KEY, DOC_KEY):
        try:
            client.create_payload_index(COLLECTION, field_name=key, field_schema=models.PayloadSchemaType.KEYWORD)
        except Exception:  # noqa: BLE001 - already exists, or not supported
            logger.debug("Payload index on %s not created", key, exc_info=True)


def _filter(device_id: str, doc_id: Optional[str] = None) -> models.Filter:
    must: list[Any] = [models.FieldCondition(key=DEVICE_KEY, match=models.MatchValue(value=device_id))]
    if doc_id:
        must.append(models.FieldCondition(key=DOC_KEY, match=models.MatchValue(value=doc_id)))
    return models.Filter(must=must)


def delete_points(client: QdrantClient, device_id: str, doc_id: Optional[str] = None) -> None:
    if not client.collection_exists(COLLECTION):
        return
    client.delete(
        collection_name=COLLECTION,
        points_selector=models.FilterSelector(filter=_filter(device_id, doc_id)),
        wait=True,
    )


def count_points(client: QdrantClient, device_id: str) -> int:
    if not client.collection_exists(COLLECTION):
        return 0
    return client.count(COLLECTION, count_filter=_filter(device_id), exact=True).count


def keep_alive(client: QdrantClient) -> None:
    """A small real read, so an idle free cluster counts as used."""
    client.scroll(COLLECTION, limit=1, with_payload=False, with_vectors=False)


def llama_filters(device_id: str):
    from llama_index.core.vector_stores import MetadataFilter, MetadataFilters

    return MetadataFilters(filters=[MetadataFilter(key=DEVICE_KEY, value=device_id)])
