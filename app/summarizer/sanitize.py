import re

CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u2028\u2029\u202a-\u202e\u2060\ufeff]")
MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
HTML_TAG = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(?:\s[^<>]*)?/?>")
URL = re.compile(r"(?:https?://|ftp://|www\.)[^\s<>\"')\]]+", re.I)
SCHEME_LINK = re.compile(r"\b(?:mailto|javascript|ftp|file):[^\s<>\"')\]]+", re.I)
EMPHASIS = re.compile(r"(\*\*|__)(.+?)\1", re.S)

def sanitize_summary(text, max_chars=1200):
    s = text or ""
    s = CONTROL.sub("", s)
    s = MD_IMAGE.sub("", s)
    s = MD_LINK.sub(r"\1", s)
    s = HTML_TAG.sub("", s)
    s = URL.sub("[link removed]", s)
    s = SCHEME_LINK.sub("[link removed]", s)
    s = re.sub(r"<\s*\[link removed\]\s*>", "[link removed]", s)
    s = EMPHASIS.sub(r"\2", s)
    s = s.replace("`", "")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    if len(s) > max_chars:
        s = s[:max_chars].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return s