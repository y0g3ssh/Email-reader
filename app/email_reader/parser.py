import re
from dataclasses import dataclass, field
from email import policy
from email.parser import BytesParser
from bs4 import BeautifulSoup, Comment

ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
HIDDEN_STYLE = re.compile(
    r"display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0|opacity\s*:\s*0", re.I
)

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
            if el.has_attr("hidden") or HIDDEN_STYLE.search(el.get("style", "")):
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