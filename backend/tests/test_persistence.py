"""Document state across restarts, and separation between devices in the database."""

import uuid

import db
import store


def _device(app_module) -> str:
    device_id = str(uuid.uuid4())
    app_module.app_db.touch(device_id)
    return device_id


def _index(app_module, device_id: str, doc_id: str, text: str) -> int:
    return app_module._index_documents(device_id, doc_id, "notes.pdf", [app_module.LlamaDocument(text=text)])


def test_interrupted_upload_is_failed_and_its_leftovers_removed(client, app_module):
    device_id = _device(app_module)
    job_id = app_module.app_db.create_job(device_id, "notes.pdf")
    app_module.app_db.update_job(job_id, "processing", doc_id="half")
    _index(app_module, device_id, "half", "Half indexed text.")
    app_module.app_db.add_figure(device_id, uuid.uuid4().hex, "half", 1, "data:image/jpeg;base64,")

    app_module.recover_interrupted_uploads()

    job = app_module.app_db.get_job(device_id, job_id)
    assert job["status"] == "failed" and "restarted" in job["detail"]
    assert store.count_points(app_module.qdrant_client, device_id) == 0
    assert app_module.app_db._all("SELECT 1 FROM figures WHERE device_id = ?", (device_id,)) == []


def test_interrupted_job_keeps_a_document_that_was_already_saved(client, app_module):
    device_id = _device(app_module)
    job_id = app_module.app_db.create_job(device_id, "notes.pdf")
    app_module.app_db.update_job(job_id, "processing", doc_id="whole")
    chunks = _index(app_module, device_id, "whole", "Fully indexed text.")
    app_module.app_db.add_document(device_id, "whole", "notes.pdf", "hash", chunks)

    app_module.recover_interrupted_uploads()

    assert app_module.app_db.get_job(device_id, job_id)["status"] == "done"
    assert app_module.app_db.get_document(device_id, "whole")
    assert store.count_points(app_module.qdrant_client, device_id) == chunks


def test_same_file_is_saved_once_per_device(client, app_module):
    first, second = _device(app_module), _device(app_module)
    assert app_module.app_db.add_document(first, "a", "notes.pdf", "same-hash", 1)
    assert not app_module.app_db.add_document(first, "b", "notes.pdf", "same-hash", 1)
    assert app_module.app_db.add_document(second, "c", "notes.pdf", "same-hash", 1)
    assert [d.doc_id for d in app_module.app_db.list_documents(first)] == ["a"]


def test_devices_cannot_read_or_delete_each_others_documents(client, session, app_module):
    owner = _device(app_module)
    chunks = _index(app_module, owner, "private", "The secret launch code is tangerine.")
    app_module.app_db.add_document(owner, "private", "notes.pdf", "hash", chunks)

    assert client.get("/api/documents", headers=session).json()["documents"] == []
    assert client.delete("/api/documents/private", headers=session).status_code == 404
    assert app_module._retrieve(session["X-Device-Id"], "secret launch code") == []
    assert client.post("/api/clear", headers=session).status_code == 200
    # The owner's id without its signed token is not enough.
    forged = {"X-Device-Id": owner, "X-Device-Token": session["X-Device-Token"]}
    assert client.get("/api/documents", headers=forged).status_code == 401

    assert app_module.app_db.get_document(owner, "private")
    assert app_module._retrieve(owner, "secret launch code")


def test_token_budget_resets_daily(client, app_module, monkeypatch):
    device_id = _device(app_module)
    monkeypatch.setattr(db, "_today", lambda: "2026-01-01")
    app_module.app_db.add(device_id, 30)
    assert app_module.app_db.add(device_id, 12) == 42
    monkeypatch.setattr(db, "_today", lambda: "2026-01-02")
    assert app_module.app_db.used(device_id) == 0
