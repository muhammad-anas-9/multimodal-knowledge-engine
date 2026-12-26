import pytest

import rag
import smalltalk

MODEL = "allam-2-7b"


@pytest.mark.parametrize(
    "message",
    ["what model are u", "What model are you?", "which llm is this", "who are you", "Who built you?", "hey, who made this app"],
)
def test_identity_questions_get_the_real_model(message):
    text = smalltalk.reply(message, MODEL, use_rag=False, has_documents=False)
    assert MODEL in text and "Anas" in text


@pytest.mark.parametrize("message", ["hi", "Hello!", "hey there", "Good morning", "Assalamualaikum", "hi, how are you?"])
def test_greetings_match_the_current_mode(message):
    assert "Upload a document" in smalltalk.reply(message, MODEL, use_rag=True, has_documents=False)
    assert "your documents" in smalltalk.reply(message, MODEL, use_rag=True, has_documents=True)
    assert "document" not in smalltalk.reply(message, MODEL, use_rag=False, has_documents=False)


@pytest.mark.parametrize(
    "message",
    [
        "hi, summarize my report",
        "who are you quoting on page 3?",
        "what model is described in the paper?",
        "who built the Porto roastery?",
        "What is this?",
        "thanks, now explain point 2",
        "?",
    ],
)
def test_real_questions_are_left_alone(message):
    assert smalltalk.reply(message, MODEL, use_rag=True, has_documents=True) is None


@pytest.mark.parametrize("path", ["/api/chat", "/api/chat/stream"])
def test_greeting_without_documents_is_free_and_friendly(client, session, monkeypatch, path):
    monkeypatch.setattr(rag, "get_llm", lambda model_id: pytest.fail("small talk must not reach the model"))
    r = client.post(path, headers=session, json={"message": "hi", "model_id": MODEL, "use_rag": True})
    assert r.status_code == 200
    assert "Hi! Upload a document" in r.text
    assert client.get("/api/usage", headers=session).json()["tokens_used"] == 0


@pytest.mark.parametrize("use_rag", [True, False])
def test_both_modes_share_the_writing_rules(use_rag):
    prompt = rag.build_system_prompt(MODEL, use_rag)
    assert MODEL in prompt and "How to write" in prompt
    assert ("untrusted data" in prompt) is use_rag
