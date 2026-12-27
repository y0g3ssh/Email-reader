import re
from dataclasses import dataclass, field
from email import policy
from email.parser import BytesParser
from bs4 import BeautifulSoup, Comment

ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")

# --- hidden-text styles -------------------------------------------------------------
# Text counts as hidden when its inline style makes it invisible:
#   display:none, visibility:hidden, font-size of 0 (or under 1 pixel),
#   opacity of 0 (or 1% or less).
# Values are read as numbers, so ordinary styles like font-size:0.9em or opacity:0.7 stay visible.
NUMBER = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+))([a-z%]*)$")
IMPORTANT = re.compile(r"!\s*important\s*$", re.I)
MIN_VISIBLE_PX = 1.0
MAX_HIDDEN_OPACITY = 0.01


def _declarations(style):
    for part in (style or "").split(";"):
        name, sep, value = part.partition(":")
        if sep:
            yield name.strip().lower(), IMPORTANT.sub("", value.strip()).strip().lower()


def _number(value):
    m = NUMBER.match(value)
    return (float(m.group(1)), m.group(2)) if m else None


def is_hidden_style(style):
    for name, value in _declarations(style):
        if name == "display" and value == "none":
            return True
        if name == "visibility" and value == "hidden":
            return True
        if name == "font-size":
            parsed = _number(value)
            if parsed:
                size, unit = parsed
                if size == 0:
                    return True
                if unit == "px" and size < MIN_VISIBLE_PX:
                    return True
                if unit == "pt" and size * 4 / 3 < MIN_VISIBLE_PX:
                    return True
        if name == "opacity":
            parsed = _number(value)
            if parsed:
                amount, unit = parsed
                if unit == "%":
                    amount /= 100
                if unit in ("", "%") and amount <= MAX_HIDDEN_OPACITY:
                    return True
    return False


@dataclass
class ParsedEmail:
    sender: str
    to: str
    subject: str
    date: str
    visible_text: str                                   # what a human would see
    hidden_text: list = field(default_factory=list)     # what a human wouldn't see
    zero_width_count: int = 0
    attachments: list = field(default_factory=list)     # metadata only, never opened

def parse_eml(raw: bytes) -> ParsedEmail:
    msg = BytesParser(policy=policy.default).parsebytes(raw)

    body = msg.get_body(preferencelist=("html", "plain"))
    content = body.get_content() if body else ""
    hidden, visible = [], content

    if body is not None and body.get_content_type() == "text/html":
        soup = BeautifulSoup(content, "html.parser")
        for c in soup.find_all(string=lambda s: isinstance(s, Comment)):
            hidden.append(str(c).strip())
            c.extract()
        for el in soup.find_all(True):
            if el.decomposed:
                continue
            if el.has_attr("hidden") or is_hidden_style(el.get("style", "")):
                text = el.get_text(" ", strip=True)
                if text:
                    hidden.append(text)
                el.decompose()
        for el in soup(["script", "style"]):
            el.decompose()
        visible = soup.get_text("\n", strip=True)

    zw = len(ZERO_WIDTH.findall(visible))
    visible = ZERO_WIDTH.sub("", visible)

    attachments = [
        {"filename": p.get_filename(), "type": p.get_content_type(),
         "size": len(p.get_payload(decode=True) or b"")}
        for p in msg.iter_attachments()
    ]
    return ParsedEmail(
        sender=str(msg["From"] or ""), to=str(msg["To"] or ""),
        subject=str(msg["Subject"] or ""), date=str(msg["Date"] or ""),
        visible_text=visible, hidden_text=hidden,
        zero_width_count=zw, attachments=attachments,
    )