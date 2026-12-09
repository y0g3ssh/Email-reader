import re

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
SENT = re.compile(r"(?<=[.!?])\s+")

def mask(text):
    return URL_RE.sub("<URL>", EMAIL_RE.sub("<EMAIL>", text))

DOTTED = re.compile(r"(?<![A-Za-z0-9.])(?:[A-Za-z]\.){2,}[A-Za-z](?![A-Za-z0-9])")

def join_dotted_letters(text):
    """Turn disguised words like I.g.n.o.r.e back into Ignore (3+ single letters joined by dots)."""
    return DOTTED.sub(lambda m: m.group(0).replace(".", ""), text)

def segments(text):
    out = []
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        out += [s.strip() for s in SENT.split(para) if s.strip()] if len(para) > 300 else [para]
    return out