"""Summaries and suggested questions after an upload, and stopping an answer."""

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from test_upload import FakeParser, FakeResult, _rate_limited, _upload, _wait, page

import ingest
import overview
import rag

REPORT = "Harbor Bean sold 1,200 bags of coffee in March 2026 and opened a shop in Bremen. " * 8


@pytest.fixture()
def model(app_module, monkeypatch):
    """Stand-in for Groq. Returns the list of texts it was given."""
    calls = []

    def create(**kwargs):
        calls.append(kwargs["messages"][-1]["content"])
        content = json.dumps(
            {
                "summary": "Sales report of Harbor Bean.",
                "questions": ["How many bags were sold?"] * 2 + ["Rent?", "Rent: it is 845 euros.", "Where is the new shop?"],
            }
        )
        message = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=SimpleNamespace(total_tokens=900))

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(overview, "_client", lambda: client)
    monkeypatch.setattr(ingest, "make_parser", lambda: FakeParser())
    monkeypatch.setattr(FakeParser, "result", FakeResult([page(1, REPORT)]))
    monkeypatch.setattr(overview, "_APP_LIMITS", overview.parse_many("1000/day"))
    client.calls, client.create = calls, create
    return client


def _upload_new(client, session, name):
    job = _wait(client, session, _upload(client, session, data=b"%PDF-1.4 " + name).json()["job_id"])
    assert job["status"] == "done", job
    return job["document"]


def test_upload_gets_a_summary_and_questions(client, session, model):
    doc = _upload_new(client, session, b"overview-1")
    assert doc["summary"] == "Sales report of Harbor Bean."
    assert doc["questions"] == ["How many bags were sold?", "Where is the new shop?"]
    assert client.get("/api/documents", headers=session).json()["documents"][0]["summary"] == doc["summary"]
    assert client.get("/api/usage", headers=session).json()["tokens_used"] == 900


def test_same_file_on_another_device_reuses_the_overview(client, session, model):
    _upload_new(client, session, b"overview-2")
    other = client.post("/api/session").json()
    other = {"X-Device-Id": other["device_id"], "X-Device-Token": other["device_token"]}
    assert _upload_new(client, other, b"overview-2")["summary"]
    assert len(model.calls) == 1
    # File names can differ between devices, so they must never reach the shared text.
    assert "report.pdf" not in model.calls[0]


def test_overview_by_an_earlier_model_is_not_reused(client, session, model, monkeypatch):
    _upload_new(client, session, b"overview-model")
    monkeypatch.setattr(overview, "SUMMARY_MODEL", "another-model")
    other = client.post("/api/session").json()
    other = {"X-Device-Id": other["device_id"], "X-Device-Token": other["device_token"]}
    assert _upload_new(client, other, b"overview-model")["summary"]
    assert len(model.calls) == 2


def test_upload_succeeds_without_an_overview(client, session, model, monkeypatch):
    def boom(**_):
        raise RuntimeError("groq down")

    with monkeypatch.context() as m:
        m.setattr(model.chat.completions, "create", boom)
        doc = _upload_new(client, session, b"overview-3")
    assert doc["summary"] is None and doc["questions"] == [] and doc["chunks"] >= 1

    monkeypatch.setattr(overview, "spend_allowance", lambda _: False)
    assert _upload_new(client, session, b"overview-4")["summary"] is None
    monkeypatch.setattr(overview, "SUMMARY_MODEL", "")
    assert _upload_new(client, session, b"overview-5")["summary"] is None
    assert model.calls == []


@pytest.mark.parametrize("retry_after,expected", [("0", "Sales report of Harbor Bean."), ("3600", None)])
def test_a_short_wait_is_retried_and_a_long_one_is_not(client, session, model, monkeypatch, retry_after, expected):
    attempts = []

    def busy_once(**kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise _rate_limited(retry_after)
        return model.create(**kwargs)

    monkeypatch.setattr(model.chat.completions, "create", busy_once)
    assert _upload_new(client, session, b"overview-busy-" + retry_after.encode())["summary"] == expected
    assert len(attempts) == (2 if expected else 1)


def test_unusable_answer_is_tried_once_more(client, session, model, monkeypatch):
    results = iter([overview.Overview("Bad.", []), overview.Overview("A report.", ["What is this about?"])])
    monkeypatch.setattr(overview, "write", lambda _: (next(results), 100))
    assert _upload_new(client, session, b"overview-unusable")["summary"] == "A report."
    assert client.get("/api/usage", headers=session).json()["tokens_used"] == 200


def test_removing_a_document_removes_its_overview(client, session, model, app_module):
    doc = _upload_new(client, session, b"overview-6")
    client.delete(f"/api/documents/{doc['doc_id']}", headers=session)
    assert app_module.app_db._all("SELECT 1 FROM document_overviews WHERE doc_id = ?", (doc["doc_id"],)) == []


def test_allowance_is_shared_by_the_whole_app(app_module, monkeypatch):
    monkeypatch.setattr(overview, "_APP_LIMITS", overview.parse_many("2/hour"))
    app_module.limiter.limiter.storage.reset()
    assert [overview.spend_allowance(app_module.limiter.limiter) for _ in range(3)] == [True, True, False]


def test_excerpt_covers_a_long_document():
    text = "".join(f"<{n:05}>" for n in range(20_000))
    short = overview.excerpt(text)
    assert len(short) <= overview.MAX_INPUT_CHARS
    assert short.startswith("<00000>") and "<19999>" in short and short.count("[...]") == 5
    assert overview.excerpt("  short  ") == "short"


@pytest.mark.parametrize("content", ["", "not json", "[]", '{"summary": " "}', '{"summary": 3, "questions": []}'])
def test_unusable_model_output_is_ignored(content):
    assert overview.parse(content) is None


def test_answer_is_found_inside_thinking_and_code_fences():
    answer = '<think>{maybe}</think>\n```json\n{"summary": "A lease.", "questions": ["How high is the rent?"]}\n```'
    assert overview.parse(answer) == overview.Overview("A lease.", ["How high is the rent?"])


def test_stopping_an_answer_stops_the_model_and_charges_what_it_wrote(client, session, app_module, monkeypatch, request):
    disconnected = threading.Event()

    class FakeGroq(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunk = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m"}
            chunk["choices"] = [{"index": 0, "delta": {"reasoning": "still thinking "}, "finish_reason": None}]
            try:
                for _ in range(500):  # ten seconds, unless the connection is closed
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(0.02)
            except OSError:
                disconnected.set()

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeGroq)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    request.addfinalizer(server.shutdown)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    llm = rag.get_llm.__wrapped__("openai/gpt-oss-20b")
    llm.api_base = f"http://127.0.0.1:{server.server_port}/v1"
    monkeypatch.setattr(rag, "get_llm", lambda m: llm)
    body = json.dumps({"message": "Think", "model_id": "openai/gpt-oss-20b", "use_rag": False}).encode()
    headers = {**session, "content-type": "application/json"}
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "path": "/api/chat/stream",
        "raw_path": b"/api/chat/stream",
        "query_string": b"",
        "scheme": "http",
        "root_path": "",
        "client": ("127.0.0.1", 1),
        "server": ("test", 80),
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
    }

    async def run():
        thinking = asyncio.Event()
        sent_body = False

        async def receive():
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": body, "more_body": False}
            await thinking.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if b"event: thought" in message.get("body", b""):
                thinking.set()

        await asyncio.wait_for(app_module.app(scope, receive, send), 10)

    client.portal.call(run)
    assert disconnected.wait(3)
    deadline = time.time() + 3
    while time.time() < deadline and not app_module.app_db.used(session["X-Device-Id"]):
        time.sleep(0.02)
    assert app_module.app_db.used(session["X-Device-Id"]) > 0
