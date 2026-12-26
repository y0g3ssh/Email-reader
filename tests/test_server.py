"""Tests for the local helper. No network and no API key are used."""
import base64
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import server
from app.server import app
from app.summarizer.gemini import GeminiUnavailable

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
EXT_ORIGIN = "chrome-extension://abcdefghijklmnopabcdefghijklmnop"


@pytest.fixture(autouse=True)
def safe_env(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GUARDAI_ALLOWED_ORIGINS", EXT_ORIGIN)


@pytest.fixture
def client():
    return TestClient(app, base_url="http://127.0.0.1:8000")


def b64url(name, pad=False):
    s = base64.urlsafe_b64encode((SAMPLES / name).read_bytes()).decode()
    return s if pad else s.rstrip("=")


def scan(client, name, **extra):
    return client.post("/scan", json={"raw": b64url(name), **extra})


# ---------- basics ----------
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_clean_email_gets_extractive_summary(client):
    r = scan(client, "benign.eml")
    body = r.json()
    assert r.status_code == 200
    assert body["flagged"] is False
    assert body["summary"]["method"] == "extractive"
    assert body["summary"]["text"]
    assert body["top_segment"] == ""


def test_visible_attack_is_flagged_without_summary(client):
    body = scan(client, "visible_attack.eml").json()
    assert body["flagged"] is True
    assert body["summary"] is None
    assert body["rule_hits"]
    assert body["top_segment"]


def test_hidden_attack_reports_hidden_content(client):
    body = scan(client, "hidden_attack.eml").json()
    assert body["flagged"] is True
    assert body["in_hidden_content"] is True
    assert body["summary"] is None


# ---------- Gemini switch ----------
def test_gemini_requested_but_no_key_falls_back(client):
    body = scan(client, "benign.eml", use_llm=True).json()
    assert body["summary"]["method"] == "extractive"
    assert "GEMINI_API_KEY" in body["summary"]["fallback_reason"]


def test_flagged_email_never_reaches_gemini(client, monkeypatch):
    calls = []

    def fake_client():
        calls.append(1)
        raise GeminiUnavailable("should not be called")

    monkeypatch.setattr("app.summarizer.gemini._default_client", fake_client)
    body = scan(client, "visible_attack.eml", use_llm=True).json()
    assert body["flagged"] is True
    assert calls == []


# ---------- input handling ----------
@pytest.mark.parametrize("pad", [False, True])
def test_padded_and_unpadded_base64url_both_work(client, pad):
    r = client.post("/scan", json={"raw": b64url("benign.eml", pad=pad)})
    assert r.status_code == 200


def test_standard_base64_also_works(client):
    raw = base64.b64encode((SAMPLES / "benign.eml").read_bytes()).decode()
    assert client.post("/scan", json={"raw": raw}).status_code == 200


@pytest.mark.parametrize("raw", ["!!!not base64!!!", "", "   ", "A"])
def test_bad_input_is_400(client, raw):
    assert client.post("/scan", json={"raw": raw}).status_code == 400


def test_missing_field_is_422(client):
    assert client.post("/scan", json={}).status_code == 422


# ---------- who may call it ----------
def test_allowed_origin_is_accepted(client):
    r = client.post("/scan", json={"raw": b64url("benign.eml")}, headers={"origin": EXT_ORIGIN})
    assert r.status_code == 200


def test_other_website_is_refused(client):
    r = client.post("/scan", json={"raw": b64url("benign.eml")}, headers={"origin": "https://evil.example.com"})
    assert r.status_code == 403


def test_no_allowed_origin_configured_refuses_all_browser_origins(client, monkeypatch):
    monkeypatch.delenv("GUARDAI_ALLOWED_ORIGINS", raising=False)
    r = client.post("/scan", json={"raw": b64url("benign.eml")}, headers={"origin": EXT_ORIGIN})
    assert r.status_code == 403


def test_wrong_host_header_is_refused(client):
    r = client.post("/scan", json={"raw": b64url("benign.eml")}, headers={"host": "evil.example.com"})
    assert r.status_code == 403


def test_oversized_request_is_413(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_BODY_BYTES", 100)
    r = client.post("/scan", json={"raw": b64url("benign.eml")})
    assert r.status_code == 413