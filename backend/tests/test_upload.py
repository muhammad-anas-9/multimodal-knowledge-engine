from llama_index.core.schema import Document


class FakeParser:
    def __init__(self, **_):
        pass

    async def aload_data(self, path):
        return [Document(text="Quarterly revenue grew 12 percent.")]


def test_upload_indexes_with_filename(client, session, app_module, monkeypatch):
    monkeypatch.setattr(app_module, "LlamaParse", FakeParser)
    r = client.post(
        "/api/upload",
        headers=session,
        files={"file": ("report.pdf", b"%PDF-1.4 fake", "application/pdf")},
    )
    assert r.status_code == 200, r.text
    assert r.json()["filename"] == "report.pdf"


def test_upload_rejects_disguised_file(client, session, app_module, monkeypatch):
    monkeypatch.setattr(app_module, "LlamaParse", FakeParser)
    r = client.post(
        "/api/upload", headers=session, files={"file": ("x.pdf", b"not a pdf", "application/pdf")}
    )
    assert r.status_code == 400


def test_upload_rejects_unknown_type(client, session):
    r = client.post("/api/upload", headers=session, files={"file": ("x.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 415
