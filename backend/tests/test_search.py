"""Search by meaning and by words, and where the search model runs."""

import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import embeddings
import keywords
import store


def _index(app_module, device_id, texts):
    app_module._index_documents(device_id, uuid.uuid4().hex, "notes.pdf", [app_module.LlamaDocument(text=t) for t in texts])


def _found(app_module, device_id, query):
    return [n.node.get_content() for n in app_module._retrieve(device_id, query)]


def _shared(a: str, b: str) -> int:
    return len(set(keywords.query_vector(a).indices) & set(keywords.passage_vector(b).indices))


@pytest.mark.parametrize(
    "query, passage",
    [
        ("RE-2026-0207", "Rechnung RE-2026-0207 vom 9. Februar"),
        ("kx-4170?", "Ersatzteil KX-4170."),
        ("Wer ist Vogelsang?", "Ansprechpartnerin Dr. Katrin Vogelsang"),
        ("Kündigungen", "Die Kündigung ist unwirksam."),
        ("warranties", "The warranty lasts two years."),
        ("1.060,00", "Gesamtbetrag 1.060,00 €"),
    ],
)
def test_keywords_match_names_codes_and_word_forms(query, passage):
    assert _shared(query, passage) >= 1


def test_keywords_ignore_filler_words():
    assert keywords.query_vector("Was ist das und wie ist es?").indices == []
    assert _shared("What is the price?", "This is what the others are for.") == 0


def test_an_exact_code_comes_first(client, app_module):
    device_id = str(uuid.uuid4())
    _index(app_module, device_id, [f"Invoice RE-2026-{n:04d} for bread flour and delivery." for n in range(1, 40)])
    assert "RE-2026-0027" in _found(app_module, device_id, "What was invoice RE-2026-0027 for?")[0]


def test_keyword_search_stays_inside_the_device(client, app_module):
    owner, stranger = str(uuid.uuid4()), str(uuid.uuid4())
    _index(app_module, owner, ["The code is TANGERINE-77."])
    _index(app_module, stranger, ["Nothing to see here."])
    assert _found(app_module, stranger, "TANGERINE-77") == ["Nothing to see here."]


def test_keywords_still_work_when_the_search_model_is_down(client, app_module, monkeypatch):
    device_id = str(uuid.uuid4())
    _index(app_module, device_id, ["Spare part KX-4410 was fitted.", "Bananas are yellow."])

    class Down:
        def query(self, text):
            raise ConnectionError("model service unavailable")

    monkeypatch.setattr(app_module, "embedder", Down())
    assert _found(app_module, device_id, "KX-4410") == ["Spare part KX-4410 was fitted."]


@pytest.mark.parametrize(
    "provider, url, hosted",
    [
        ("", "https://abc.us-east-1-0.aws.cloud.qdrant.io:6333", True),
        ("auto", "http://qdrant:6333", False),
        ("auto", "https://cloud.qdrant.io.example.com", False),
        ("auto", "", False),
        ("local", "https://abc.us-east-1-0.aws.cloud.qdrant.io", False),
        ("qdrant", "http://localhost:6333", True),
    ],
)
def test_where_the_search_model_runs(monkeypatch, provider, url, hosted):
    monkeypatch.setenv("EMBED_PROVIDER", provider)
    monkeypatch.setenv("QDRANT_URL", url)
    assert embeddings.use_hosted() is hosted


def test_hosted_model_gets_text_instead_of_vectors(monkeypatch):
    """What goes over the wire to Qdrant Cloud, checked against a stand-in server."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def _reply(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            requests.append((self.path, json.loads(body) if body else None))
            result = [{"points": []}, {"points": []}] if "batch" in self.path else {"operation_id": 1, "status": "completed"}
            data = json.dumps({"result": result, "status": "ok", "time": 0}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = do_PUT = _reply

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("EMBED_PROVIDER", "qdrant")
        monkeypatch.setenv("QDRANT_URL", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setenv("QDRANT_API_KEY", "")
        client, mode = store.connect()
        assert mode == "server"
        embedder = embeddings.load()
        store.add_passages(client, embedder, [store.Passage("Miete", "vertrag.pdf Miete", {store.DEVICE_KEY: "d"})])
        assert store.search(client, embedder, "d", "Wie hoch ist die Miete?", 5) == []
    finally:
        server.shutdown()
        server.server_close()

    upsert = next(body for path, body in requests if path.startswith(f"/collections/{store.COLLECTION}/points?"))
    vector = upsert["points"][0]["vector"]
    assert vector["meaning"] == {"text": "passage: vertrag.pdf Miete", "model": embeddings.MODEL}
    assert vector["words"]["indices"]
    assert upsert["points"][0]["payload"] == {"device_id": "d", "text": "Miete"}
    query = next(body for path, body in requests if "query/batch" in path)["searches"][0]
    assert query["query"]["nearest"] == {"text": "query: Wie hoch ist die Miete?", "model": embeddings.MODEL}
    assert query["filter"]["must"][0]["match"]["value"] == "d"
