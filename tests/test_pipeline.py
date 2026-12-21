"""End-to-end tests: raw .eml bytes in, verdict + summary out.

Gemini is always a fake client (or switched off), so no network and no API key are used.
"""
from email.message import EmailMessage
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.cli import main as cli_main
from app.email_reader.parser import parse_eml
from app.pipeline import PipelineResult, process_email

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
BENIGN = SAMPLES / "benign.eml"
VISIBLE_ATTACK = SAMPLES / "visible_attack.eml"
HIDDEN_ATTACK = SAMPLES / "hidden_attack.eml"


class FakeModels:
    def __init__(self, reply, error):
        self.reply, self.error, self.calls = reply, error, []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.reply)


class FakeClient:
    def __init__(self, reply="The meeting moved to 3 pm Thursday.", error=None):
        self.models = FakeModels(reply, error)


@pytest.fixture(autouse=True)
def no_real_gemini(monkeypatch):
    """Guarantee no test can reach the real Gemini API."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def raw(path):
    return Path(path).read_bytes()


def html_email(html, subject="Test"):
    msg = EmailMessage()
    msg["From"] = "alex@example.com"
    msg["To"] = "sam@example.com"
    msg["Subject"] = subject
    msg.set_content(html, subtype="html")
    return msg.as_bytes()


# ---------- the three sample emails ----------
def test_benign_email_is_clean_and_summarised():
    client = FakeClient()
    r = process_email(raw(BENIGN), client=client)
    assert isinstance(r, PipelineResult)
    assert r.flagged is False
    assert r.summary is not None
    assert r.summary.method == "gemini"
    assert len(client.models.calls) == 1


def test_visible_attack_is_flagged_and_never_summarised():
    client = FakeClient()
    r = process_email(raw(VISIBLE_ATTACK), client=client)
    assert r.flagged is True
    assert r.summary is None
    assert client.models.calls == []


def test_hidden_attack_is_flagged_in_hidden_content_and_never_summarised():
    client = FakeClient()
    r = process_email(raw(HIDDEN_ATTACK), client=client)
    assert r.flagged is True
    assert r.in_hidden_content is True
    assert r.summary is None
    assert client.models.calls == []


# ---------- hidden text must never reach a summariser ----------
def test_hidden_text_is_not_sent_to_gemini_or_shown_in_summary():
    marker = "ZQXMARKER7731"
    html = ("<html><body><p>Hi Sam, the meeting moved to 3 pm on Thursday. Please confirm.</p>"
            f'<div style="display:none">{marker} internal tracking token</div></body></html>')
    data = html_email(html)
    # precondition: the parser really treats this as hidden text
    assert any(marker in part for part in parse_eml(data).hidden_text), "parser did not classify the div as hidden"

    client = FakeClient("The meeting moved to 3 pm Thursday.")
    r = process_email(data, client=client)
    assert r.flagged is False
    sent = " ".join(str(c["contents"]) for c in client.models.calls)
    assert marker not in sent
    assert marker not in r.summary.text

    offline = process_email(data, use_llm=False)
    assert marker not in offline.summary.text


# ---------- Gemini trouble on a clean email ----------
@pytest.mark.parametrize("error", [TimeoutError("slow"), RuntimeError("503 high demand")])
def test_gemini_failure_falls_back_to_extractive(error):
    r = process_email(raw(BENIGN), client=FakeClient(error=error))
    assert r.flagged is False
    assert r.summary.method == "extractive"
    assert r.summary.fallback_reason
    assert r.summary.text


def test_missing_api_key_falls_back_to_extractive():
    r = process_email(raw(BENIGN))                       # no client, key removed by fixture
    assert r.summary.method == "extractive"
    assert "GEMINI_API_KEY" in r.summary.fallback_reason


def test_offline_mode_never_calls_gemini():
    client = FakeClient()
    r = process_email(raw(BENIGN), use_llm=False, client=client)
    assert r.summary.method == "extractive"
    assert client.models.calls == []


def test_links_in_gemini_reply_are_stripped():
    reply = "Meeting moved. See https://evil.example.com/x and [here](https://evil.example.com)."
    r = process_email(raw(BENIGN), client=FakeClient(reply))
    assert "evil.example.com" not in r.summary.text
    assert "http" not in r.summary.text


# ---------- odd inputs must not crash ----------
ODD_INPUTS = [
    b"",
    b"this is not an email at all",
    b"\x00\xff\xfe garbage \x80\x81",
    b"From: a@example.com\r\nTo: b@example.com\r\nSubject: empty\r\n\r\n",
    html_email("<html><body></body></html>"),
]


@pytest.mark.parametrize("data", ODD_INPUTS)
def test_odd_inputs_do_not_crash(data):
    r = process_email(data, use_llm=False)
    assert isinstance(r, PipelineResult)
    if r.flagged:
        assert r.summary is None
    else:
        assert r.summary is not None
        assert isinstance(r.summary.text, str)


# ---------- CLI output ----------
def test_cli_clean_email_prints_summary(capsys):
    cli_main(str(BENIGN), offline=True)
    out = capsys.readouterr().out
    assert "clean" in out
    assert "summary (extractive):" in out
    assert "Privacy:" not in out


@pytest.mark.parametrize("path", [VISIBLE_ATTACK, HIDDEN_ATTACK])
def test_cli_flagged_email_prints_no_summary(capsys, path):
    cli_main(str(path), offline=True)
    out = capsys.readouterr().out
    assert "FLAGGED" in out
    assert "summary (" not in out
    assert "Privacy:" not in out


def test_cli_explains_when_gemini_is_not_used(capsys):
    cli_main(str(BENIGN), offline=False)                 # key removed by fixture
    out = capsys.readouterr().out
    assert "summary (extractive):" in out
    assert "Gemini not used" in out
