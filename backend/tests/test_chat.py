from llama_index.core.llms import ChatMessage, ChatResponse, MessageRole
from llama_index.core.schema import Document

import rag


class FakeLLM:
    def __init__(self, text="Paris is the capital [1]."):
        self.text = text
        self.calls = []

    def chat(self, messages):
        self.calls.append(messages)
        return ChatResponse(
            message=ChatMessage(role=MessageRole.ASSISTANT, content=self.text),
            additional_kwargs={"prompt_tokens": 90, "completion_tokens": 10, "total_tokens": 100},
        )


def _install_llm(monkeypatch, llm):
    monkeypatch.setattr(rag, "get_llm", lambda model_id: llm)


def _index(app_module, device_headers, texts, doc_id="doc1"):
    device_id = device_headers["X-Device-Id"]
    docs = [Document(text=t, metadata={"page": i + 1}) for i, t in enumerate(texts)]
    chunks = app_module._index_documents(device_id, doc_id, "facts.pdf", docs)
    app_module.app_db.add_document(device_id, doc_id, "facts.pdf", doc_id, chunks)


def test_rag_makes_one_llm_call_and_returns_sources(client, session, app_module, monkeypatch):
    llm = FakeLLM()
    _install_llm(monkeypatch, llm)
    _index(app_module, session, ["The capital of France is Paris.", "Bananas are yellow fruit."])

    r = client.post(
        "/api/chat",
        headers=session,
        json={"message": "What is the capital of France?", "model_id": "openai/gpt-oss-20b", "use_rag": True},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(llm.calls) == 1
    assert body["tokens_used_this_turn"] == 100
    assert body["sources"] and body["sources"][0]["file_name"] == "facts.pdf"
    assert "Paris" in body["sources"][0]["text"]
    prompt = llm.calls[0][-1].content
    assert "[1]" in prompt and "capital of France is Paris" in prompt
    assert "untrusted data" in llm.calls[0][0].content


def test_rag_with_empty_kb_skips_llm(client, session, monkeypatch):
    llm = FakeLLM()
    _install_llm(monkeypatch, llm)
    r = client.post(
        "/api/chat", headers=session, json={"message": "Say something", "model_id": "openai/gpt-oss-20b", "use_rag": True}
    )
    assert r.status_code == 200
    assert r.json()["tokens_used_this_turn"] == 0
    assert llm.calls == []


def test_irrelevant_question_short_circuits(client, session, app_module, monkeypatch):
    monkeypatch.setattr(rag, "RAG_SIMILARITY_CUTOFF", 0.35)  # off by default
    llm = FakeLLM()
    _install_llm(monkeypatch, llm)
    _index(app_module, session, ["The capital of France is Paris."])
    r = client.post(
        "/api/chat",
        headers=session,
        json={"message": "zebra quantum lollipop", "model_id": "openai/gpt-oss-20b", "use_rag": True},
    )
    assert r.status_code == 200
    assert r.json()["text"] == rag.NOT_FOUND_MESSAGE
    assert llm.calls == []


def test_history_is_sent_to_the_model(client, session, monkeypatch):
    llm = FakeLLM("Sure.")
    _install_llm(monkeypatch, llm)
    history = [
        {"role": "user", "content": "List three fruits."},
        {"role": "assistant", "content": "1. Apple 2. Pear 3. Plum"},
    ]
    r = client.post(
        "/api/chat",
        headers=session,
        json={"message": "Explain point 2", "model_id": "openai/gpt-oss-20b", "use_rag": False, "history": history},
    )
    assert r.status_code == 200, r.text
    roles = [m.role for m in llm.calls[0]]
    assert roles == [MessageRole.SYSTEM, MessageRole.USER, MessageRole.ASSISTANT, MessageRole.USER]


def test_think_tags_are_split_out(client, session, monkeypatch):
    _install_llm(monkeypatch, FakeLLM("<think>reasoning here</think>Final answer"))
    r = client.post(
        "/api/chat", headers=session, json={"message": "Say something", "model_id": "openai/gpt-oss-20b", "use_rag": False}
    )
    body = r.json()
    assert body["text"] == "Final answer"
    assert body["thought_process"] == "reasoning here"


def test_unknown_model_rejected(client, session):
    r = client.post("/api/chat", headers=session, json={"message": "Say something", "model_id": "evil/model", "use_rag": False})
    assert r.status_code == 400


def test_missing_session_rejected(client):
    r = client.post("/api/chat", json={"message": "Say something", "model_id": "openai/gpt-oss-20b"})
    assert r.status_code == 401


def test_trim_history_respects_budget():
    turns = [rag.Turn("assistant", "orphan")] + [rag.Turn("user" if i % 2 == 0 else "assistant", "x" * 10) for i in range(20)]
    kept = rag.trim_history(turns)
    assert len(kept) <= rag.HISTORY_MAX_TURNS
    assert kept[0].role == "user"


def test_devices_cannot_see_each_others_documents(client, session, app_module, monkeypatch):
    llm = FakeLLM()
    _install_llm(monkeypatch, llm)
    _index(app_module, session, ["The secret launch code is 4242."])

    other = client.post("/api/session").json()
    other_headers = {"X-Device-Id": other["device_id"], "X-Device-Token": other["device_token"]}
    _index(app_module, other_headers, ["Cats sleep a lot."], doc_id="doc2")

    r = client.post(
        "/api/chat",
        headers=other_headers,
        json={"message": "What is the secret launch code?", "model_id": "openai/gpt-oss-20b", "use_rag": True},
    )
    assert r.status_code == 200
    assert all("4242" not in s["text"] for s in r.json()["sources"])
    assert all("4242" not in m.content for call in llm.calls for m in call)


def test_token_usage_is_tracked_on_the_server(client, session, monkeypatch):
    _install_llm(monkeypatch, FakeLLM())
    for _ in range(2):
        client.post(
            "/api/chat", headers=session, json={"message": "Say something", "model_id": "openai/gpt-oss-20b", "use_rag": False}
        )
    assert client.get("/api/usage", headers=session).json()["tokens_used"] == 200
