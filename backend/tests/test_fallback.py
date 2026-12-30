"""Model switching, against a local stand-in for Groq so the real client and its errors are used."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import openai
import pytest
from llama_index.core.schema import Document

import fallback
import rag

BIG, SMALL, QWEN, ALLAM = "openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "allam-2-7b"


class FakeGroq:
    """Answers like Groq. ``problems`` maps a model to (status, headers), or to "cut" to break mid-answer."""

    def __init__(self):
        self.problems = {}
        self.asked = []
        self.prompts = []
        groq = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                model = body["model"]
                groq.asked.append(model)
                groq.prompts.append(body["messages"][0]["content"])
                problem = groq.problems.get(model)
                if isinstance(problem, tuple):
                    status, headers = problem
                    return self._send(status, "application/json", {"error": {"message": "secret internals"}}, headers)
                message = {"role": "assistant", "content": f"Answer from {model}"}
                base = {"id": "1", "created": 1, "model": model}
                if not body.get("stream"):
                    choice = {"index": 0, "message": message, "finish_reason": "stop"}
                    return self._send(200, "application/json", {**base, "object": "chat.completion", "choices": [choice]}, {})
                chunk = {**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": message}]}
                events = f"data: {json.dumps(chunk)}\n\n"
                events += 'data: {"error": {"message": "secret internals"}}\n\n' if problem == "cut" else "data: [DONE]\n\n"
                return self._send(200, "text/event-stream", events, {})

            def _send(self, status, content_type, body, headers):
                data = (body if isinstance(body, str) else json.dumps(body)).encode()
                self.send_response(status)
                for key, value in {"Content-Type": content_type, "Content-Length": str(len(data)), **headers}.items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"


@pytest.fixture()
def groq(monkeypatch):
    fake = FakeGroq()
    threading.Thread(target=fake.server.serve_forever, daemon=True).start()
    real = rag.get_llm.__wrapped__

    def get_llm(model_id):
        llm = real(model_id)
        llm.api_base = fake.url
        return llm

    monkeypatch.setattr(rag, "get_llm", get_llm)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


BUSY = (429, {"retry-after": "120"})


def _stream(client, session, model=BIG, message="Say something"):
    r = client.post("/api/chat/stream", headers=session, json={"message": message, "model_id": model, "use_rag": False})
    assert r.status_code == 200, r.text
    events = []
    for block in r.text.strip().split("\n\n"):
        event, data = block.splitlines()
        events.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


def _chat(client, session, model=BIG):
    return client.post("/api/chat", headers=session, json={"message": "Say something", "model_id": model, "use_rag": False})


def test_chosen_model_answers_when_it_is_free(client, session, groq):
    name, done = _stream(client, session)[-1]
    assert (name, done["model_id"]) == ("done", BIG)
    assert groq.asked == [BIG]


def test_stream_switches_when_busy_and_shows_one_answer(client, session, groq):
    groq.problems[BIG] = BUSY
    events = _stream(client, session)
    assert [e for e, _ in events] == ["sources", "delta", "done"]
    done = events[-1][1]
    assert done["model_id"] == SMALL
    assert done["text"] == f"Answer from {SMALL}"
    assert SMALL in groq.prompts[-1] and BIG not in groq.prompts[-1]  # it knows which model it is


def test_plain_chat_switches_too(client, session, groq):
    groq.problems[BIG] = BUSY
    body = _chat(client, session).json()
    assert (body["model_id"], body["text"]) == (SMALL, f"Answer from {SMALL}")


def test_busy_model_is_skipped_until_it_is_free_again(client, session, groq, monkeypatch):
    groq.problems[BIG] = BUSY
    _stream(client, session)
    _stream(client, session)
    assert groq.asked == [BIG, SMALL, SMALL]

    groq.problems.clear()
    now = fallback.time.monotonic()
    monkeypatch.setattr(fallback.time, "monotonic", lambda: now + 121)
    assert _stream(client, session)[-1][1]["model_id"] == BIG


@pytest.mark.parametrize("status", [404, 413, 498, 500, 503])
def test_other_provider_problems_switch(client, session, groq, status):
    groq.problems[BIG] = (status, {})
    assert _stream(client, session)[-1][1]["model_id"] == SMALL


@pytest.mark.parametrize("status", [400, 401])
def test_errors_another_model_cannot_fix_do_not_switch(client, session, groq, status):
    groq.problems[BIG] = (status, {})
    assert _stream(client, session)[-1][0] == "error"
    assert groq.asked == [BIG]


def test_allam_is_never_a_fallback_but_can_be_replaced(client, session, groq):
    groq.problems.update({BIG: BUSY, SMALL: BUSY, QWEN: BUSY})
    assert _stream(client, session)[-1][0] == "error"
    assert ALLAM not in groq.asked
    assert _stream(client, session, ALLAM)[-1][1]["model_id"] == ALLAM

    fallback._resume_at.clear()
    groq.problems = {ALLAM: BUSY}
    assert _stream(client, session, ALLAM)[-1][1]["model_id"] == BIG


def test_all_busy_says_how_long_to_wait(client, session, groq):
    groq.problems.update({BIG: (429, {"retry-after": "900"}), SMALL: (429, {"retry-after": "20"}), QWEN: BUSY})
    for _ in range(2):  # the second time, without asking Groq
        name, data = _stream(client, session)[-1]
        assert (name, data["status"]) == ("error", 429)
        assert data["detail"] == "All models are busy right now. Please try again in about 20 seconds."
    assert groq.asked == [BIG, SMALL, QWEN]

    r = _chat(client, session)
    assert r.status_code == 429
    assert 1 <= int(r.headers["retry-after"]) <= 20
    assert client.get("/api/usage", headers=session).json()["tokens_used"] == 0


def test_no_switch_once_text_is_on_screen(client, session, groq):
    groq.problems[BIG] = "cut"
    events = _stream(client, session)
    assert [e for e, _ in events] == ["sources", "delta", "error"]
    assert "secret" not in events[-1][1]["detail"]
    assert groq.asked == [BIG]


def test_timeout_only_affects_later_questions():
    error = openai.APITimeoutError(request=httpx.Request("POST", "http://groq"))
    assert not fallback.should_switch(BIG, error)
    assert fallback.candidates(BIG) == [SMALL, QWEN]


def test_a_caller_can_limit_the_fallbacks():
    def ask(model):
        if model != QWEN:
            raise openai.APIConnectionError(request=httpx.Request("POST", "http://groq"))
        return "ok"

    assert fallback.call(BIG, ask, fallbacks=(BIG, QWEN)) == ("ok", QWEN)
    assert fallback.candidates(SMALL, fallbacks=(BIG, QWEN)) == [SMALL, BIG, QWEN]
    with pytest.raises(openai.APIConnectionError):
        fallback.call(BIG, ask, fallbacks=(BIG,))


def test_comparisons_never_switch_to_the_small_model(client, session, app_module, groq):
    device_id = session["X-Device-Id"]
    for doc_id, text in {"old": "The rent is 845 euros.", "new": "The rent is 910 euros."}.items():
        chunks = app_module._index_documents(device_id, doc_id, f"{doc_id}.pdf", [Document(text=text)])
        app_module.app_db.add_document(device_id, doc_id, f"{doc_id}.pdf", doc_id, chunks)
    body = {"message": "Compare them", "model_id": BIG, "use_rag": True, "compare": ["old", "new"]}

    groq.problems[BIG] = BUSY
    answer = client.post("/api/chat", headers=session, json=body).json()
    assert answer["model_id"] == QWEN
    assert answer["comparison"]["documents"] == ["old.pdf", "new.pdf"]
    assert QWEN in groq.prompts[-1]

    groq.problems[QWEN] = BUSY
    assert client.post("/api/chat", headers=session, json=body).status_code == 429
    assert '"status": 429' in client.post("/api/chat/stream", headers=session, json=body).text
    assert SMALL not in groq.asked
    # Picked by hand, it still answers.
    answer = client.post("/api/chat", headers=session, json={**body, "model_id": SMALL}).json()
    assert answer["model_id"] == SMALL
