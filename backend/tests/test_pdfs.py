"""Keeping original PDFs and serving them to their owner only."""

import uuid
from types import SimpleNamespace

import pytest

import ingest
import pdfs
import vision

PDF = b"%PDF-1.4 " + bytes(range(256)) * 5000  # Larger than one stored part.


def _bbox(x, y, w, h):
    return SimpleNamespace(x=x, y=y, w=w, h=h)


def _page():
    return SimpleNamespace(
        page=1,
        md="# Anmeldung\n\nMax Mustermann",
        text="",
        width=600,
        height=800,
        images=[SimpleNamespace(name="chart.png", original_width=400, original_height=400, x=60, y=400, width=300, height=200)],
        items=[
            SimpleNamespace(md="# Anmeldung", value="Anmeldung", bBox=_bbox(60, 80, 300, 40)),
            SimpleNamespace(md="Max Mustermann", value="Max Mustermann", bBox=_bbox(60, 9000, 300, 40)),
        ],
    )


class FakeParser:
    async def aparse(self, path):
        async def image(name):
            return b"image"

        return SimpleNamespace(pages=[_page()], aget_image_data=image)


@pytest.fixture(autouse=True)
def fakes(monkeypatch, tmp_path):
    monkeypatch.setattr(ingest, "make_parser", FakeParser)
    monkeypatch.setattr(vision, "is_large_enough", lambda data: True)
    monkeypatch.setattr(vision, "describe", lambda data: vision.ImageDescription("A bar chart.", 10))
    monkeypatch.setattr(vision, "thumbnail_data_url", lambda data: "data:image/jpeg;base64,")
    monkeypatch.setattr(pdfs, "CACHE_DIR", tmp_path / "cache")


def _upload(client, headers, name="form.pdf", data=PDF) -> str:
    body = client.post("/api/upload", headers=headers, files={"file": (name, data)}).json()
    if body["status"] == "duplicate":
        return body["document"]["doc_id"]
    while True:
        job = client.get(f"/api/upload/{body['job_id']}", headers=headers).json()
        if job["status"] in ("done", "failed"):
            assert job["status"] == "done", job
            return job["document"]["doc_id"]


def _other(client):
    body = client.post("/api/session").json()
    return {"X-Device-Id": body["device_id"], "X-Device-Token": body["device_token"]}


def test_owner_gets_the_original_even_after_the_disk_is_wiped(client, session, app_module):
    url = f"/api/documents/{_upload(client, session)}/file"
    first = client.get(url, headers=session)
    assert first.status_code == 200 and first.content == PDF
    assert first.headers["content-type"] == "application/pdf"
    assert "no-store" in first.headers["cache-control"]
    pdfs.forget(session["X-Device-Id"])
    assert client.get(url, headers=session).content == PDF


def test_other_devices_cannot_open_it(client, session):
    doc_id = _upload(client, session)
    client.get(f"/api/documents/{doc_id}/file", headers=session)  # Now also cached on disk.
    other = _other(client)
    for path in ("file", "pages/1/regions"):
        assert client.get(f"/api/documents/{doc_id}/{path}", headers=other).status_code == 404
        assert client.get(f"/api/documents/{doc_id}/{path}").status_code == 401
        forged = {**other, "X-Device-Id": session["X-Device-Id"]}
        assert client.get(f"/api/documents/{doc_id}/{path}", headers=forged).status_code == 401


@pytest.mark.parametrize("how", ["delete", "clear", "expire"])
def test_removed_with_the_document(client, session, app_module, how):
    device_id, doc_id = session["X-Device-Id"], _upload(client, session)
    client.get(f"/api/documents/{doc_id}/file", headers=session)
    if how == "delete":
        client.delete(f"/api/documents/{doc_id}", headers=session)
    elif how == "clear":
        client.post("/api/clear", headers=session)
    else:
        app_module.app_db._exec("UPDATE devices SET last_seen = 0 WHERE device_id = ?", (device_id,))
        app_module.cleanup_stale_devices()
    for table in ("pdfs", "pdf_parts", "pdf_regions"):
        assert app_module.app_db._all(f"SELECT 1 FROM {table} WHERE device_id = ?", (device_id,)) == []
    assert not list(pdfs.CACHE_DIR.glob("*/*.pdf"))
    assert client.get(f"/api/documents/{doc_id}/file", headers=session).status_code == 404


def test_regions_are_page_fractions_and_skip_impossible_ones(client, session, app_module):
    doc_id = _upload(client, session)
    text, figure = client.get(f"/api/documents/{doc_id}/pages/1/regions", headers=session).json()["regions"]
    assert text == {"text": "# Anmeldung", "box": [0.1, 0.1, 0.5, 0.05]}
    assert figure["box"] == [0.1, 0.5, 0.5, 0.25] and figure["figure_id"]
    assert client.get(f"/api/documents/{doc_id}/pages/2/regions", headers=session).json() == {"regions": []}


def test_oldest_pdf_makes_room_and_uploading_again_restores_it(client, session, app_module, monkeypatch):
    app_module.app_db._exec("DELETE FROM pdfs")
    app_module.app_db._exec("DELETE FROM pdf_parts")
    monkeypatch.setattr(pdfs, "MAX_TOTAL_BYTES", len(PDF) + 100)
    first, second = _upload(client, session), _upload(client, session, "b.pdf", PDF + b"2")
    assert client.get(f"/api/documents/{first}/file", headers=session).status_code == 404
    assert client.get(f"/api/documents/{second}/file", headers=session).status_code == 200
    assert _upload(client, session) == first
    assert client.get(f"/api/documents/{first}/file", headers=session).content == PDF


def test_too_large_to_keep_is_still_indexed(client, session, monkeypatch):
    monkeypatch.setattr(pdfs, "MAX_FILE_BYTES", 10)
    doc_id = _upload(client, session)
    assert client.get(f"/api/documents/{doc_id}/file", headers=session).status_code == 404


def test_cache_stays_within_its_limit(client, session, app_module, monkeypatch, tmp_path):
    monkeypatch.setattr(pdfs, "CACHE_BYTES", len(PDF) + 100)
    device_id = session["X-Device-Id"]
    source = tmp_path / "in.pdf"
    source.write_bytes(PDF)
    for doc_id in ("a", "b"):
        pdfs.save(app_module.app_db, device_id, doc_id, str(source))
        assert pdfs.fetch(app_module.app_db, device_id, doc_id).read_bytes() == PDF
    assert [p.stem for p in pdfs.CACHE_DIR.glob("*/*.pdf")] == ["b"]


def test_files_without_a_document_are_pruned(client, session, app_module, tmp_path):
    source = tmp_path / "in.pdf"
    source.write_bytes(PDF)
    device_id, kept, orphan = session["X-Device-Id"], _upload(client, session), uuid.uuid4().hex
    pdfs.save(app_module.app_db, device_id, orphan, str(source))
    app_module.cleanup_stale_devices()
    assert app_module.app_db.pdf_size(device_id, orphan) is None
    assert app_module.app_db.pdf_size(device_id, kept) == len(PDF)
