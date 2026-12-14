"""Test setup: stub the embedding model, LlamaParse and Groq so tests run offline."""

import hashlib
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

os.environ.setdefault("DEVICE_TOKEN_SECRET", "test-secret")
os.environ.setdefault("GROQ_API_KEY", "test")
os.environ.setdefault("LLAMA_CLOUD_API_KEY", "test")
os.environ.setdefault("RATE_LIMIT_CHAT", "1000/minute")
os.environ.setdefault("RATE_LIMIT_CHAT_PER_IP", "1000/minute")
os.environ.setdefault("RATE_LIMIT_UPLOAD", "1000/minute")
os.environ.setdefault("RATE_LIMIT_UPLOAD_PER_IP", "1000/minute")
os.environ.setdefault("RATE_LIMIT_SESSION", "1000/minute")
os.environ.setdefault("QDRANT_URL", ":memory:")
os.environ.setdefault("APP_DB_PATH", ":memory:")

DIM = 384


def _vec(text: str) -> np.ndarray:
    """Deterministic bag-of-words vector so similar texts score higher."""
    v = np.zeros(DIM, dtype=np.float32)
    for word in text.lower().split():
        h = int(hashlib.md5(word.strip(".,?!:;").encode()).hexdigest(), 16)
        v[h % DIM] += 1.0
    n = np.linalg.norm(v)
    return v / n if n else v + 1e-3


class FakeTextEmbedding:
    def __init__(self, model_name: str = "", **_):
        self.model_name = model_name

    def query_embed(self, query):
        queries = [query] if isinstance(query, str) else list(query)
        return (_vec(q) for q in queries)

    def passage_embed(self, texts):
        return (_vec(t) for t in texts)

    def embed(self, texts, **_):
        return (_vec(t) for t in texts)


fake_fastembed = types.ModuleType("fastembed")
fake_fastembed.TextEmbedding = FakeTextEmbedding
sys.modules["fastembed"] = fake_fastembed


@pytest.fixture()
def app_module():
    import main

    return main


@pytest.fixture()
def client(app_module):
    from fastapi.testclient import TestClient

    with TestClient(app_module.app) as c:
        yield c


@pytest.fixture()
def session(client):
    body = client.post("/api/session").json()
    return {"X-Device-Id": body["device_id"], "X-Device-Token": body["device_token"]}
