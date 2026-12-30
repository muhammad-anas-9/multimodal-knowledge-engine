"""Passage storage and search: one Qdrant collection shared by all devices,
isolated by a ``device_id`` payload filter on every read and delete.

Each passage has two vectors: its meaning (see embeddings.py) and its words (see
keywords.py). A search uses both and merges the two result lists.

Connection, in order of preference:
- QDRANT_URL (+ QDRANT_API_KEY): a Qdrant server or Qdrant Cloud. Recommended.
- QDRANT_PATH: Qdrant's embedded on-disk mode. Persists if the disk does.
- neither: in-memory, for local experiments only (lost on restart).
"""

from __future__ import annotations

import itertools
import logging
import os
import uuid
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence

from qdrant_client import QdrantClient, models

import embeddings
import keywords

logger = logging.getLogger("rag_api.store")

# A new embedding model needs a new collection: vectors from two models can't be compared.
COLLECTION = os.getenv("QDRANT_COLLECTION", "passages_e5_small")
MEANING, WORDS = "meaning", "words"
_UPSERT_BATCH = 16
# How strongly first places are favoured when merging. 2 is also Qdrant's own default.
RANK_CONSTANT = 2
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
        return QdrantClient(
            url=url, api_key=os.getenv("QDRANT_API_KEY") or None, timeout=30, cloud_inference=embeddings.use_hosted()
        ), "server"
    return QdrantClient(path=path), "local"


def ensure_collection(client: QdrantClient, mode: str) -> None:
    """Create the shared collection plus keyword indexes for the per-device filter."""
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            COLLECTION,
            vectors_config={MEANING: models.VectorParams(size=embeddings.DIMENSIONS, distance=models.Distance.COSINE)},
            sparse_vectors_config={WORDS: models.SparseVectorParams(modifier=models.Modifier.IDF)},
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


@dataclass
class Passage:
    text: str  # shown to the language model and the user
    search_text: str  # what gets searched: the text plus its file name and headings
    metadata: dict[str, Any]


@dataclass
class StoredPassage:
    id: str
    text: str
    metadata: dict[str, Any]


@dataclass
class Hit:
    id: str
    text: str
    metadata: dict[str, Any]
    similarity: Optional[float]  # None when only the keyword search found it


def add_passages(client: QdrantClient, embedder: Any, passages: Iterable[Passage]) -> None:
    """Metadata must include DEVICE_KEY and DOC_KEY, or the passage can't be found or deleted."""
    remaining = iter(passages)
    while batch := list(itertools.islice(remaining, _UPSERT_BATCH)):
        meanings = embedder.passages([p.search_text for p in batch])
        client.upsert(
            COLLECTION,
            points=[
                models.PointStruct(
                    id=str(uuid.uuid4()),
                    vector={MEANING: meaning, WORDS: keywords.passage_vector(p.search_text)},
                    payload={**p.metadata, "text": p.text},
                )
                for p, meaning in zip(batch, meanings, strict=True)
            ],
            wait=True,
        )


def passages(client: QdrantClient, device_id: str, doc_id: str, limit: int) -> list[StoredPassage]:
    """Every passage of one document, up to the limit, in no particular order."""
    found: list[StoredPassage] = []
    offset = None
    while len(found) < limit:
        points, offset = client.scroll(
            COLLECTION, scroll_filter=_filter(device_id, doc_id), limit=min(256, limit - len(found)), offset=offset
        )
        for point in points:
            payload = dict(point.payload or {})
            found.append(StoredPassage(str(point.id), payload.pop("text", ""), payload))
        if offset is None:
            break
    return found


def meanings(client: QdrantClient, ids: Sequence[str]) -> dict[str, list[float]]:
    """The stored meaning vectors of these passages, so nothing is embedded again."""
    if not ids:
        return {}
    points = client.retrieve(COLLECTION, ids=list(ids), with_payload=False, with_vectors=[MEANING])
    return {str(p.id): p.vector[MEANING] for p in points}


def search(
    client: QdrantClient, embedder: Any, device_id: str, query: str, limit: int, doc_id: Optional[str] = None
) -> list[Hit]:
    """The best passages by meaning and by words, merged. Optionally from one document only."""
    mine = _filter(device_id, doc_id)
    common = {"filter": mine, "limit": limit, "with_payload": True}
    words = keywords.query_vector(query)
    by_words = models.QueryRequest(
        query=words,
        using=WORDS,
        # How rare a word is depends on this user's documents, not everyone's.
        params=models.SearchParams(idf=models.IdfCorpusParams(corpus=mine)),
        **common,
    )
    requests = [by_words] if words.indices else []
    try:
        by_meaning = models.QueryRequest(query=embedder.query(query), using=MEANING, **common)
        meaning, *rest = client.query_batch_points(COLLECTION, [by_meaning, *requests])
    except Exception:
        # Hosted embedding is a separate service. If it's down, exact words still work.
        if not requests:
            raise
        logger.exception("Search by meaning failed; using keywords only")
        return _merge([], client.query_batch_points(COLLECTION, requests)[0].points)
    return _merge(meaning.points, rest[0].points if rest else [])


def _merge(by_meaning: Sequence[Any], by_words: Sequence[Any]) -> list[Hit]:
    """Reciprocal rank fusion. A high place in either list counts, a place in both counts most."""
    scores: dict[Any, float] = {}
    points: dict[Any, Any] = {}
    for results in (by_meaning, by_words):
        for rank, point in enumerate(results):
            scores[point.id] = scores.get(point.id, 0.0) + 1 / (RANK_CONSTANT + rank)
            points.setdefault(point.id, point)
    similarity = {p.id: p.score for p in by_meaning}
    hits = []
    for point_id in sorted(scores, key=scores.__getitem__, reverse=True):
        payload = dict(points[point_id].payload or {})
        hits.append(Hit(id=str(point_id), text=payload.pop("text", ""), metadata=payload, similarity=similarity.get(point_id)))
    return hits
