import io
import time
from types import SimpleNamespace

import httpx
import openai
import pytest
from PIL import Image

import ingest
import vision


def png_bytes(size=(300, 200), color=(200, 30, 30)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, format="PNG")
    return out.getvalue()


class FakeResult:
    """Stand-in for LlamaParse's JobResult."""

    def __init__(self, pages, images=None):
        self.pages = pages
        self.images = images or {}

    async def aget_image_data(self, name):
        return self.images[name]


def page(number, md, images=()):
    return SimpleNamespace(
        page=number,
        md=md,
        text=md,
        images=[SimpleNamespace(name=n, original_width=w, original_height=h) for n, w, h in images],
    )


class FakeParser:
    result = FakeResult([page(1, "Quarterly revenue grew 12 percent.")])

    async def aparse(self, path):
        return self.result


class BrokenParser:
    async def aparse(self, path):
        raise RuntimeError("upstream exploded with secret details")


@pytest.fixture(autouse=True)
def fake_parser(app_module, monkeypatch):
    monkeypatch.setattr(vision, "_resume_at", 0.0)
    monkeypatch.setattr(ingest, "make_parser", lambda: FakeParser())
    monkeypatch.setattr(
        vision, "describe", lambda data: vision.ImageDescription("A bar chart of revenue: 2023 is 10, 2024 is 12.", 2100)
    )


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
    r = _upload(client, session)
    assert r.status_code == 202, r.text
    job = _wait(client, session, r.json()["job_id"])
    assert job["status"] == "done"
    assert job["document"]["file_name"] == "report.pdf"
    assert job["document"]["chunks"] >= 1

    docs = client.get("/api/documents", headers=session).json()["documents"]
    assert [d["file_name"] for d in docs] == ["report.pdf"]


def test_duplicate_upload_is_not_indexed_twice(client, session, app_module, monkeypatch):
    _wait(client, session, _upload(client, session).json()["job_id"])
    r = _upload(client, session, name="copy.pdf")
    assert r.status_code == 200
    assert r.json()["status"] == "duplicate"
    assert len(client.get("/api/documents", headers=session).json()["documents"]) == 1


def test_delete_document_removes_its_chunks(client, session, app_module, monkeypatch):
    import store

    job = _wait(client, session, _upload(client, session).json()["job_id"])
    device_id = session["X-Device-Id"]
    assert store.count_points(app_module.qdrant_client, device_id) > 0

    r = client.delete(f"/api/documents/{job['document']['doc_id']}", headers=session)
    assert r.status_code == 200
    assert store.count_points(app_module.qdrant_client, device_id) == 0
    assert client.get("/api/documents", headers=session).json()["documents"] == []


def test_clear_removes_everything_for_this_device_only(client, session, app_module, monkeypatch):
    import store

    _wait(client, session, _upload(client, session).json()["job_id"])
    other = client.post("/api/session").json()
    other_h = {"X-Device-Id": other["device_id"], "X-Device-Token": other["device_token"]}
    _wait(client, other_h, _upload(client, other_h).json()["job_id"])

    assert client.post("/api/clear", headers=session).status_code == 200
    assert store.count_points(app_module.qdrant_client, session["X-Device-Id"]) == 0
    assert store.count_points(app_module.qdrant_client, other["device_id"]) > 0


def test_parse_failure_reports_friendly_error(client, session, app_module, monkeypatch):
    monkeypatch.setattr(ingest, "make_parser", lambda: BrokenParser())
    job = _wait(client, session, _upload(client, session, data=b"%PDF-1.4 other").json()["job_id"])
    assert job["status"] == "failed"
    assert "secret" not in job["detail"]


def test_other_device_cannot_read_job(client, session, app_module, monkeypatch):
    job_id = _upload(client, session, data=b"%PDF-1.4 third").json()["job_id"]
    other = client.post("/api/session").json()
    other_h = {"X-Device-Id": other["device_id"], "X-Device-Token": other["device_token"]}
    assert client.get(f"/api/upload/{job_id}", headers=other_h).status_code == 404


def test_inactive_devices_are_cleaned_up(client, session, app_module, monkeypatch):
    import store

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


def test_pdf_figures_are_described_indexed_and_shown_as_sources(client, session, app_module, monkeypatch):
    result = FakeResult(
        [
            page(1, "Annual report intro.", images=[("img_p1_1.png", 600, 400), ("page_1.jpg", 1200, 1600)]),
            page(2, "Staff section.", images=[("img_p2_tiny.png", 32, 32)]),
        ],
        images={"img_p1_1.png": png_bytes()},
    )
    monkeypatch.setattr(FakeParser, "result", result)
    job = _wait(client, session, _upload(client, session, data=b"%PDF-1.4 figures").json()["job_id"])
    assert job["status"] == "done", job
    # Two text pages plus one figure (the screenshot and the tiny icon are skipped).
    assert job["document"]["chunks"] == 3
    # Vision tokens count against the device budget.
    assert client.get("/api/usage", headers=session).json()["tokens_used"] == 2100

    nodes = app_module._retrieve(session["X-Device-Id"], "bar chart revenue 2024")
    figure = next(n for n in nodes if n.node.metadata.get("content_type") == "figure")
    assert figure.node.metadata["page"] == 1

    import rag

    monkeypatch.setattr(rag, "RAG_SIMILARITY_CUTOFF", 0.0)
    prepared = app_module._prepare(
        app_module.ChatRequest(message="bar chart revenue 2024", model_id="openai/gpt-oss-20b"),
        "openai/gpt-oss-20b",
        session["X-Device-Id"],
    )
    messages_for, sources = prepared
    figure_sources = [s for s in sources if s.figure_id]
    assert figure_sources and figure_sources[0].image.startswith("data:image/jpeg;base64,")
    assert figure_sources[0].as_dict()["kind"] == "figure"
    assert "image in report.pdf, page 1" in messages_for("openai/gpt-oss-20b")[-1].content


def test_image_upload_is_described(client, session, monkeypatch):
    monkeypatch.setattr(FakeParser, "result", FakeResult([page(1, "")]))
    r = client.post("/api/upload", headers=session, files={"file": ("chart.png", png_bytes(), "image/png")})
    job = _wait(client, session, r.json()["job_id"])
    assert job["status"] == "done", job
    assert job["document"]["chunks"] == 1


def test_vision_failure_does_not_fail_upload(client, session, monkeypatch):
    def boom(data):
        raise RuntimeError("vision down")

    monkeypatch.setattr(vision, "describe", boom)
    r = client.post("/api/upload", headers=session, files={"file": ("photo.jpg", _jpeg(), "image/jpeg")})
    job = _wait(client, session, r.json()["job_id"])
    # The page text is kept, with a note about the image.
    assert job["status"] == "done", job
    assert "1 image couldn't be read" in job["document"]["note"]


def _rate_limited(retry_after):
    headers = {} if retry_after is None else {"retry-after": str(retry_after)}
    response = httpx.Response(429, headers=headers, request=httpx.Request("POST", "https://groq.test"))
    return openai.RateLimitError("rate limit", response=response, body=None)


def _figures(monkeypatch, count):
    names = [f"img_{i}.png" for i in range(count)]
    pages = [page(1, "Intro.", images=[(n, 600, 400) for n in names])]
    monkeypatch.setattr(FakeParser, "result", FakeResult(pages, {n: png_bytes() for n in names}))


def _describe_with(monkeypatch, outcomes):
    """Make vision.describe raise or return each outcome in turn, then succeed."""
    calls, outcomes = [], list(outcomes)

    def describe(data):
        calls.append(data)
        outcome = outcomes.pop(0) if outcomes else vision.ImageDescription("A chart.", 100)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(vision, "describe", describe)
    return calls


def test_rate_limited_images_are_retried_until_all_are_read(client, session, monkeypatch):
    _figures(monkeypatch, 3)
    calls = _describe_with(monkeypatch, [vision.ImageDescription("A chart.", 100), _rate_limited(0), _rate_limited(0)])
    r = _upload(client, session, data=b"%PDF-1.4 busy")
    job = _wait(client, session, r.json()["job_id"])
    assert job["status"] == "done", job
    assert job["document"]["chunks"] == 4 and job["document"]["note"] is None
    assert len(calls) == 5


def test_upload_says_when_it_is_waiting_for_images(client, session, monkeypatch):
    _figures(monkeypatch, 1)
    _describe_with(monkeypatch, [_rate_limited(1)])
    job_id = _upload(client, session, data=b"%PDF-1.4 waiting").json()["job_id"]
    details, deadline = set(), time.time() + 10
    while time.time() < deadline:
        job = client.get(f"/api/upload/{job_id}", headers=session).json()
        details.add(job["detail"])
        if job["status"] == "done":
            break
        time.sleep(0.05)
    assert job["status"] == "done" and job["detail"] is None
    assert any(d and "longer than usual" in d for d in details)


def test_images_still_missing_after_the_wait_are_noted(client, session, monkeypatch):
    _figures(monkeypatch, 3)
    calls = _describe_with(monkeypatch, [vision.ImageDescription("A chart.", 100), _rate_limited(3600)])
    job = _wait(client, session, _upload(client, session, data=b"%PDF-1.4 daily").json()["job_id"])
    assert job["status"] == "done", job
    assert job["document"]["chunks"] == 2
    assert "2 images couldn't be read" in job["document"]["note"]
    assert len(calls) == 2  # no point in trying the third image
    # The note is still there after a page reload, and goes away with the document.
    assert client.get("/api/documents", headers=session).json()["documents"][0]["note"] == job["document"]["note"]
    client.delete(f"/api/documents/{job['document']['doc_id']}", headers=session)
    import main

    assert main.app_db._all("SELECT 1 FROM document_notes WHERE device_id = ?", (session["X-Device-Id"],)) == []


def test_connection_error_is_retried_once(client, session, monkeypatch):
    async def no_sleep(_):
        pass

    monkeypatch.setattr(vision, "asyncio", SimpleNamespace(sleep=no_sleep))
    error = openai.APIConnectionError(request=httpx.Request("POST", "https://groq.test"))
    _figures(monkeypatch, 2)
    calls = _describe_with(monkeypatch, [error, vision.ImageDescription("A chart.", 100), error, error])
    job = _wait(client, session, _upload(client, session, data=b"%PDF-1.4 flaky").json()["job_id"])
    assert len(calls) == 4
    assert "1 image couldn't be read" in job["document"]["note"]


def test_images_beyond_the_limit_are_noted(client, session, monkeypatch):
    monkeypatch.setattr(vision, "MAX_FIGURES_PER_DOCUMENT", 2)
    _figures(monkeypatch, 5)
    job = _wait(client, session, _upload(client, session, data=b"%PDF-1.4 many").json()["job_id"])
    assert job["document"]["chunks"] == 3
    assert "first 2 images" in job["document"]["note"] and "3 more" in job["document"]["note"]


def test_image_file_that_cannot_be_read_asks_to_try_later(client, session, monkeypatch):
    monkeypatch.setattr(FakeParser, "result", FakeResult([page(1, "")]))
    _describe_with(monkeypatch, [_rate_limited(3600)])
    r = client.post("/api/upload", headers=session, files={"file": ("chart.png", png_bytes(), "image/png")})
    job = _wait(client, session, r.json()["job_id"])
    assert job["status"] == "failed" and "try again later" in job["detail"]


def test_retry_after_header():
    assert vision._retry_after(_rate_limited("7.5")) == 7.5
    assert vision._retry_after(_rate_limited(None)) == vision._DEFAULT_RETRY_SECONDS
    assert vision._retry_after(_rate_limited("nan")) == vision._DEFAULT_RETRY_SECONDS


def _jpeg():
    out = io.BytesIO()
    Image.new("RGB", (200, 200), (0, 0, 255)).save(out, format="JPEG")
    return out.getvalue()


def test_thumbnails_are_small():
    url = vision.thumbnail_data_url(png_bytes((3000, 2000)))
    assert url.startswith("data:image/jpeg;base64,") and len(url) < 60_000
