import json

from llama_index.core.llms import ChatMessage, ChatResponse, MessageRole
from llama_index.core.schema import Document, NodeWithScore, TextNode

import rag


class StreamingLLM:
    def __init__(self, pieces, fail_after=None):
        self.pieces = pieces
        self.fail_after = fail_after

    def stream_chat(self, messages):
        def gen():
            text = ""
            for i, piece in enumerate(self.pieces):
                if self.fail_after is not None and i == self.fail_after:
                    raise RuntimeError("provider blew up: secret internals")
                text += piece
                yield ChatResponse(
                    message=ChatMessage(role=MessageRole.ASSISTANT, content=text),
                    delta=piece,
                    raw={"choices": [{"delta": {"content": piece}}]},
                )

        return gen()


def _events(response):
    events = []
    for block in response.text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_stream_sends_deltas_then_done(client, session, monkeypatch):
    monkeypatch.setattr(rag, "get_llm", lambda m: StreamingLLM(["<think>hm</think>", "Hello", " world"]))
    r = client.post(
        "/api/chat/stream",
        headers=session,
        json={"message": "Say something", "model_id": "openai/gpt-oss-20b", "use_rag": False},
    )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = _events(r)
    assert events[0] == ("sources", [])
    assert [e for e, _ in events].count("delta") == 3
    name, done = events[-1]
    assert name == "done"
    assert done["text"] == "Hello world"
    assert done["thought_process"] == "hm"
    assert done["tokens_used_this_turn"] > 0
    assert client.get("/api/usage", headers=session).json()["tokens_used"] == done["tokens_used_this_turn"]


def test_stream_error_is_friendly_and_still_charged(client, session, monkeypatch):
    monkeypatch.setattr(rag, "get_llm", lambda m: StreamingLLM(["partial ", "more"], fail_after=1))
    r = client.post(
        "/api/chat/stream",
        headers=session,
        json={"message": "Say something", "model_id": "openai/gpt-oss-20b", "use_rag": False},
    )
    name, data = _events(r)[-1]
    assert name == "error"
    assert "secret" not in data["detail"]
    assert client.get("/api/usage", headers=session).json()["tokens_used"] > 0


def test_markdown_chunking_keeps_sections_and_tables_together():
    text = (
        "# Revenue\n\nIntro paragraph.\n\n| Year | Revenue |\n|---|---|\n| 2023 | 10 |\n| 2024 | 12 |\n\n"
        "# Staff\n\nWe have 40 people."
    )
    nodes = rag.split_documents([Document(text=text)])
    contents = [n.get_content() for n in nodes]
    assert len(nodes) == 2
    assert "| 2024 | 12 |" in contents[0] and "| Year | Revenue |" in contents[0]
    assert "40 people" in contents[1]


def test_reranker_reorders_and_cutoff_applies(monkeypatch):
    class FakeReranker:
        def rerank(self, query, docs):
            return [10.0 if "best" in d else 0.0 for d in docs]

    monkeypatch.setattr(rag, "get_reranker", lambda: FakeReranker())
    nodes = [
        NodeWithScore(node=TextNode(text="ok match"), score=0.9),
        NodeWithScore(node=TextNode(text="best match"), score=0.6),
        NodeWithScore(node=TextNode(text="noise"), score=0.1),
    ]
    selected = rag.select_nodes(nodes, "q", cutoff=0.35)
    assert [n.node.get_content() for n in selected] == ["best match", "ok match"]


def test_multi_page_upload_records_page_numbers(client, session, app_module):
    device_id = session["X-Device-Id"]
    docs = [Document(text="Intro page."), Document(text="The warranty lasts 24 months.")]
    app_module._index_documents(device_id, "d1", "manual.pdf", docs)
    nodes = app_module._retrieve(device_id, "How long is the warranty?")
    pages = {n.node.get_content(): n.node.metadata.get("page") for n in nodes}
    assert pages["The warranty lasts 24 months."] == 2
