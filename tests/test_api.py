import pytest

pytest.importorskip("httpx")
pytest.importorskip("spacy")
from fastapi.testclient import TestClient  # noqa: E402

from api import main  # noqa: E402


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main.service, "analyze", lambda text: {"input": text})
    monkeypatch.setattr(main, "limiter", main.RateLimiter(0))
    return TestClient(main.app, raise_server_exceptions=False)


def test_limits(client):
    ok, long = "ሀ" * main.MAX_CHARS, "ሀ" * (main.MAX_CHARS + 1)
    assert client.post("/analyze", json={"text": ok}).status_code == 200
    assert client.post("/analyze", json={"text": long}).status_code == 422
    assert client.post("/analyze", json={"text": ""}).status_code == 422
    assert client.post("/analyze/batch", json={"texts": [long]}).status_code == 422
    assert client.post("/analyze/batch", json={"texts": [ok] * 6}).status_code == 413
    assert client.post("/analyze", content=b"x" * (main.MAX_BODY_BYTES + 1)).status_code == 413


def test_internal_errors_are_not_shown(client, monkeypatch):
    def boom(text):
        raise RuntimeError("/secret/path")
    monkeypatch.setattr(main.service, "analyze", boom)
    r = client.post("/analyze", json={"text": "ሰላም"})
    assert r.status_code == 500 and "secret" not in r.text


def test_rate_limit(client, monkeypatch):
    monkeypatch.setattr(main, "limiter", main.RateLimiter(2))
    codes = [client.post("/analyze", json={"text": "ሰላም"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    lim = main.RateLimiter(1)
    assert lim.allow("a", 0) and not lim.allow("a", 59) and lim.allow("a", 61) and lim.allow("b", 61)


def test_site_and_security_headers(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "default-src 'self'" in r.headers["content-security-policy"]
    assert client.get("/app.js").status_code == 200
