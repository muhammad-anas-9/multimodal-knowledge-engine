import time

import pytest
from llama_index.core.schema import Document
from test_chat import FakeLLM, _install_llm
from test_stream_and_retrieval import StreamingLLM, _events

import compare
import db

OLD = """# Lease

Contract number: L-2025

## 1. Rent

| Item | Monthly |
|---|---|
| Base rent | 845 € |
| Heating | 95 € |

## 2. Pets

Hamsters are allowed. Dogs and cats need written approval from the landlord.

## 3. House rules

Please keep quiet after 22:00. Charcoal grills are forbidden on balconies.
"""
NEW = (
    OLD.replace("L-2025", "L-2026")
    .replace("845 €", "910 €")
    .replace(" Charcoal grills are forbidden on balconies.", "")
    .replace("## 3. House", "## 3. Smoking\n\nSmoking in the stairwell is forbidden.\n\n## 4. House")
)


def _add(app_module, session, files):
    device_id = session["X-Device-Id"]
    for doc_id, (name, text) in files.items():
        chunks = app_module._index_documents(device_id, doc_id, name, [Document(text=text, metadata={"page": 1})])
        app_module.app_db.add_document(device_id, doc_id, name, doc_id, chunks)


def _ask(client, session, message, **extra):
    body = {"message": message, "model_id": "openai/gpt-oss-20b", "use_rag": True, **extra}
    return client.post("/api/chat", headers=session, json=body)


@pytest.fixture()
def leases(app_module, session):
    _add(app_module, session, {"old": ("lease_2025.pdf", OLD), "new": ("lease_2026.pdf", NEW)})


def test_versions_send_only_what_differs(client, session, leases, monkeypatch):
    llm = FakeLLM("| Rent | 845 € [1] | 910 € [2] |")
    _install_llm(monkeypatch, llm)
    body = _ask(client, session, "What changed between these two contracts?").json()

    prompt = llm.calls[0][-1].content
    for text in ("845 €", "910 €", "L-2025", "L-2026", "Charcoal grills", "Smoking in the stairwell", "| Item | Monthly |"):
        assert text in prompt
    # Identical text isn't sent, and a clause that only got a new number isn't a change.
    for text in ("Heating", "Hamsters", "quiet after 22:00"):
        assert text not in prompt
    assert body["comparison"] == {"documents": ["lease_2025.pdf", "lease_2026.pdf"], "note": None}
    # A citation opens the whole passage, from the right document.
    rent = [s for s in body["sources"] if "Base rent" in s["text"]]
    assert {(s["doc_id"], "845" in s["text"]) for s in rent} == {("old", True), ("new", False)}
    for source in body["sources"]:
        side = "A" if source["doc_id"] == "old" else "B"
        assert f"[{source['id']}] (document {side}, page 1)" in prompt


def test_identical_text_needs_no_model(client, session, app_module, monkeypatch):
    llm = FakeLLM()
    _install_llm(monkeypatch, llm)
    _add(app_module, session, {"a": ("a.docx", OLD), "b": ("b.pdf", OLD.replace("## 2.", "## 5.").replace("L-2025", "L–2025"))})
    body = _ask(client, session, "Compare the two documents").json()
    assert "no differences" in body["text"] and body["tokens_used_this_turn"] == 0
    assert llm.calls == []


def test_chosen_documents_win_and_keep_their_order(client, session, app_module, leases, monkeypatch):
    llm = FakeLLM()
    _install_llm(monkeypatch, llm)
    _add(app_module, session, {"x": ("other.pdf", "Bananas are yellow.")})
    body = _ask(client, session, "Compare them", compare=["new", "old"]).json()
    assert body["comparison"]["documents"] == ["lease_2026.pdf", "lease_2025.pdf"]
    assert "Bananas" not in llm.calls[0][-1].content


@pytest.mark.parametrize("path", ["/api/chat", "/api/chat/stream"])
def test_bad_choices_are_refused(client, session, leases, path):
    def status(ids):
        body = {"message": "Compare", "model_id": "openai/gpt-oss-20b", "compare": ids}
        return client.post(path, headers=session, json=body).status_code

    assert status(["old", "old"]) == 404
    assert status(["old", "someone-elses"]) == 404
    assert status(["old"]) == 422


def test_asks_which_two_when_there_are_more(client, session, app_module, leases, monkeypatch):
    llm = FakeLLM()
    _install_llm(monkeypatch, llm)
    _add(app_module, session, {"x": ("other.pdf", "Bananas are yellow.")})
    assert "You have 3 documents" in _ask(client, session, "Compare my documents").json()["text"]
    assert llm.calls == []


def test_topic_is_searched_in_both_documents(client, session, app_module, monkeypatch):
    llm = FakeLLM()
    _install_llm(monkeypatch, llm)
    many = "\n\n".join(f"# Part {i}\n\nWarranty rule {i}: warranty lasts {i} months." for i in range(1, 9))
    _add(app_module, session, {"a": ("a.pdf", many), "b": ("b.pdf", "# Terms\n\nThe warranty ends after ten years.")})
    body = _ask(client, session, "Compare the warranty in both documents").json()
    assert {s["doc_id"] for s in body["sources"]} == {"a", "b"}


def test_long_documents_stay_in_budget_and_say_so(client, session, app_module, monkeypatch):
    llm = FakeLLM()
    _install_llm(monkeypatch, llm)

    def text(word):
        return "\n\n".join(f"# {word} {i}\n\n" + f"{word} sentence number {i} goes on. " * 30 for i in range(20))

    _add(app_module, session, {"a": ("a.pdf", text("Apple")), "b": ("b.pdf", text("Pear"))})
    body = _ask(client, session, "Compare the two documents").json()
    assert len(llm.calls[0][-1].content) < compare.MAX_CHARS * 1.1
    assert "of 40 sections" in body["comparison"]["note"]


def test_stream_carries_the_comparison(client, session, leases, monkeypatch):
    import rag

    monkeypatch.setattr(rag, "get_llm", lambda m: StreamingLLM(["The rent rose."]))
    r = client.post(
        "/api/chat/stream", headers=session, json={"message": "What changed?", "model_id": "openai/gpt-oss-20b", "use_rag": True}
    )
    name, done = _events(r)[-1]
    assert name == "done" and done["comparison"]["documents"] == ["lease_2025.pdf", "lease_2026.pdf"]


def _docs(*names):
    return [db.Document(name, name, 1, time.time()) for name in names]


@pytest.mark.parametrize(
    "message, topic",
    [
        ("What changed between these two contracts?", ""),
        ("Compare the two documents in a table please", ""),
        ("Was hat sich geändert?", ""),
        ("Vergleiche die beiden Verträge", ""),
        ("Compare the notice period in both contracts", "notice period"),
        ("Vergleiche die Kündigungsfrist in den Verträgen", "kündigungsfrist"),
        ("How does lease_2026.pdf differ from lease_2025.pdf?", ""),
        ("Compare the 2025 and the 2026 rent", "rent"),
    ],
)
def test_comparisons_are_recognised(message, topic):
    request = compare.detect(message, _docs("lease_2025.pdf", "lease_2026.pdf"))
    assert request is not None and request.documents is not None
    assert request.topic == topic


@pytest.mark.parametrize(
    "message",
    ["What is the rent?", "What is the difference between gross and net rent?", "How did revenue change in Q4?", "Hello"],
)
def test_normal_questions_stay_normal(message):
    assert compare.detect(message, _docs("lease_2025.pdf", "lease_2026.pdf")) is None


def test_named_documents_are_found_among_many():
    documents = _docs("lease_2025.pdf", "lease_2026.pdf", "cv.pdf")
    request = compare.detect("What changed from the 2026 to the 2025 lease?", documents)
    assert [d.file_name for d in request.documents] == ["lease_2026.pdf", "lease_2025.pdf"]
    assert compare.detect("Compare the vacation days in my contracts", documents) is None


def test_abbreviations_and_dates_stay_in_one_piece():
    text = "Der Kellerraum Nr. K-12 gehört dazu. Das Mietverhältnis beginnt am 1. April 2025. Es ist unbefristet."
    assert [u.text for u in compare.split_units(text)][0] == "Der Kellerraum Nr. K-12 gehört dazu."
    assert not any(u.text.startswith("April") for u in compare.split_units(text))


def test_new_clause_numbers_are_ignored_however_the_heading_is_written():
    keys = {compare.split_units(line)[0].key for line in ("### ***§ 8 Subletting***", "## 7. Subletting", "**§ 9 Subletting**")}
    assert keys == {"subletting"}
    assert not compare.split_units("The **rent** is due on the **third**")[0].heading


def test_numbered_names_put_the_older_document_first():
    request = compare.detect("What changed?", _docs("lease_2026.pdf", "lease_2025.pdf"))
    assert [d.file_name for d in request.documents] == ["lease_2025.pdf", "lease_2026.pdf"]
    # Otherwise the order of upload decides.
    request = compare.detect("What changed?", _docs("offer.pdf", "contract.pdf"))
    assert [d.file_name for d in request.documents] == ["offer.pdf", "contract.pdf"]
