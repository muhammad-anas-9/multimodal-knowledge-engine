def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok"}
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json()["status"] == "ready"


def test_models_endpoint_lists_allowlist(client):
    body = client.get("/api/models").json()
    assert body["default"] in body["models"]


def test_errors_carry_request_id(client):
    r = client.post("/api/chat", json={})
    assert r.headers.get("X-Request-ID")
    assert "request_id" in r.json()
