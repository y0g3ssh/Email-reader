from email.message import EmailMessage

import pytest

from app.email_reader.parser import is_hidden_style, parse_eml
from app.pipeline import process_email


def html_email(html, subject="Test"):
    msg = EmailMessage()
    msg["From"] = "alex@example.com"
    msg["To"] = "sam@example.com"
    msg["Subject"] = subject
    msg.set_content(html, subtype="html")
    return msg.as_bytes()


# ---------- the style check on its own ----------
HIDDEN = [
    "display:none",
    "display: none !important",
    "DISPLAY:NONE",
    "color:red; display:none",
    "visibility:hidden",
    "font-size:0",
    "font-size: 0px",
    "font-size:0.0em",
    "font-size:0 !important",
    "font-size:.5px",
    "font-size:0.99px",
    "font-size:0.5pt",
    "opacity:0",
    "opacity: 0.0",
    "opacity:0%",
    "opacity:0.01",
    "opacity:1%",
]

VISIBLE = [
    "",
    None,
    "color:#fff",
    "display:block",
    "visibility:visible",
    "font-size:0.9em",
    "font-size: 0.85rem",
    "font-size:14px",
    "font-size:1px",
    "font-size:100%",
    "font-size:smaller",
    "opacity:0.5",
    "opacity:0.7",
    "opacity: 50%",
    "opacity:1",
]


@pytest.mark.parametrize("style", HIDDEN)
def test_invisible_styles_are_hidden(style):
    assert is_hidden_style(style) is True


@pytest.mark.parametrize("style", VISIBLE)
def test_ordinary_styles_stay_visible(style):
    assert is_hidden_style(style) is False


def test_style_with_a_data_url_does_not_confuse_the_check():
    assert is_hidden_style("background:url(data:image/png;base64,AAAA); display:none") is True
    assert is_hidden_style("background:url(data:image/png;base64,AAAA); color:red") is False


# ---------- through the whole parser ----------
@pytest.mark.parametrize("style", ["display:none", "font-size:0", "opacity:0", "visibility:hidden"])
def test_hidden_text_is_still_moved_out_of_visible_text(style):
    html = f'<html><body><p>Hello there.</p><div style="{style}">SECRETMARKER</div></body></html>'
    p = parse_eml(html_email(html))
    assert any("SECRETMARKER" in h for h in p.hidden_text)
    assert "SECRETMARKER" not in p.visible_text


@pytest.mark.parametrize("style", ["font-size:0.9em", "opacity:0.7", "font-size: 0.85rem; opacity: 0.6"])
def test_small_or_faded_text_is_not_treated_as_hidden(style):
    html = f'<html><body><p>Hello there.</p><p style="{style}">Fine print about the offer.</p></body></html>'
    p = parse_eml(html_email(html))
    assert p.hidden_text == []
    assert "Fine print about the offer." in p.visible_text


def test_hidden_attribute_still_works():
    html = "<html><body><p>Hello.</p><div hidden>HIDDENATTR</div></body></html>"
    p = parse_eml(html_email(html))
    assert any("HIDDENATTR" in h for h in p.hidden_text)
    assert "HIDDENATTR" not in p.visible_text


# ---------- what the bug used to break ----------
def test_faded_newsletter_text_reaches_the_summary_and_is_not_a_hidden_find():
    html = ('<html><body><p>Hi team,</p>'
            '<p style="font-size:0.9em; opacity:0.7">Please confirm your seat by Friday.</p>'
            '</body></html>')
    r = process_email(html_email(html), use_llm=False)
    assert r.flagged is False
    assert r.in_hidden_content is False
    assert "Friday" in r.summary.text