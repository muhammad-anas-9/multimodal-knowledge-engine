import time

from llama_index.core.schema import Document


class FakeParser:
    def __init__(self, **_):
        pass

    async def aload_data(self, path):
        return [Document(text="Quarterly revenue grew 12 percent.")]


class BrokenParser(FakeParser):
    async def aload_data(self, path):
        raise RuntimeError("upstream exploded with secret details")


def _wait(client, headers, job_id, timeout=10):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/upload/{job_id}", headers=headers).json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.05)
    raise AssertionError("upload job did not finish")


def _upload(client, headers, name="report.pdf", data=b"%PDF-1.4 fake"):
    return client.post("/api/upload", headers=headers, files={"file": (name, data, "application/pdf")})


def test_upload_runs_in_background_and_lists_document(client, session, app_module, monkeypatch):
    monkeypatch.setattr(app_module, "LlamaParse", FakeParser)
    r = _upload(client, session)
    assert r.status_code == 202, r.text
    job = _wait(client, session, r.json()["job_id"])
    assert job["status"] == "done"
    assert job["document"]["file_name"] == "report.pdf"
    assert job["document"]["chunks"] >= 1

    docs = client.get("/api/documents", headers=session).json()["documents"]
    assert [d["file_name"] for d in docs] == ["report.pdf"]


def test_duplicate_upload_is_not_indexed_twice(client, session, app_module, monkeypatch):
    monkeypatch.setattr(app_module, "LlamaParse", FakeParser)
    _wait(client, session, _upload(client, session).json()["job_id"])
    r = _upload(client, session, name="copy.pdf")
    assert r.status_code == 200
    assert r.json()["status"] == "duplicate"
    assert len(client.get("/api/documents", headers=session).json()["documents"]) == 1


def test_delete_document_removes_its_chunks(client, session, app_module, monkeypatch):
    import store

    monkeypatch.setattr(app_module, "LlamaParse", FakeParser)
    job = _wait(client, session, _upload(client, session).json()["job_id"])
    device_id = session["X-Device-Id"]
    assert store.count_points(app_module.qdrant_client, device_id) > 0

    r = client.delete(f"/api/documents/{job['document']['doc_id']}", headers=session)
    assert r.status_code == 200
    assert store.count_points(app_module.qdrant_client, device_id) == 0
    assert client.get("/api/documents", headers=session).json()["documents"] == []


def test_clear_removes_everything_for_this_device_only(client, session, app_module, monkeypatch):
    import store

    monkeypatch.setattr(app_module, "LlamaParse", FakeParser)
    _wait(client, session, _upload(client, session).json()["job_id"])
    other = client.post("/api/session").json()
    other_h = {"X-Device-Id": other["device_id"], "X-Device-Token": other["device_token"]}
    _wait(client, other_h, _upload(client, other_h).json()["job_id"])

    assert client.post("/api/clear", headers=session).status_code == 200
    assert store.count_points(app_module.qdrant_client, session["X-Device-Id"]) == 0
    assert store.count_points(app_module.qdrant_client, other["device_id"]) > 0


def test_parse_failure_reports_friendly_error(client, session, app_module, monkeypatch):
    monkeypatch.setattr(app_module, "LlamaParse", BrokenParser)
    job = _wait(client, session, _upload(client, session, data=b"%PDF-1.4 other").json()["job_id"])
    assert job["status"] == "failed"
    assert "secret" not in job["detail"]


def test_other_device_cannot_read_job(client, session, app_module, monkeypatch):
    monkeypatch.setattr(app_module, "LlamaParse", FakeParser)
    job_id = _upload(client, session, data=b"%PDF-1.4 third").json()["job_id"]
    other = client.post("/api/session").json()
    other_h = {"X-Device-Id": other["device_id"], "X-Device-Token": other["device_token"]}
    assert client.get(f"/api/upload/{job_id}", headers=other_h).status_code == 404


def test_inactive_devices_are_cleaned_up(client, session, app_module, monkeypatch):
    import store

    monkeypatch.setattr(app_module, "LlamaParse", FakeParser)
    _wait(client, session, _upload(client, session, data=b"%PDF-1.4 fourth").json()["job_id"])
    device_id = session["X-Device-Id"]
    app_module.app_db._exec("UPDATE devices SET last_seen = 0 WHERE device_id = ?", (device_id,))
    assert app_module.cleanup_stale_devices() >= 1
    assert store.count_points(app_module.qdrant_client, device_id) == 0
    assert not app_module.app_db.has_documents(device_id)


def test_upload_rejects_disguised_file(client, session):
    assert _upload(client, session, name="x.pdf", data=b"not a pdf").status_code == 400


def test_upload_rejects_unknown_type(client, session):
    r = client.post("/api/upload", headers=session, files={"file": ("x.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 415
