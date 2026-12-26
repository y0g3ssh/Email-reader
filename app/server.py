"""Local helper for the GuardAI browser extension.

Run from the project root:
    uvicorn app.server:app --host 127.0.0.1 --port 8000

It listens on this computer only. The extension sends it one email (as Gmail's raw
base64 text) and gets back the verdict and, for clean emails, a summary.
Browsers always tell the server which website a request came from (the Origin header),
so requests from any page other than your extension are refused.
"""
import base64
import binascii
import os
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.pipeline import _default_detector, process_email

try:                                   # optional: lets GEMINI_API_KEY live in a .env file
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

MAX_BODY_BYTES = 8_000_000             # about 6 MB of email once decoded
LOCAL_HOSTS = {"127.0.0.1", "localhost"}


def _allowed_origins():
    """Comma-separated list, e.g. chrome-extension://<your extension id>"""
    raw = os.environ.get("GUARDAI_ALLOWED_ORIGINS", "")
    return {o.strip() for o in raw.split(",") if o.strip()}


@asynccontextmanager
async def lifespan(app):
    _default_detector()                # load the model once at start-up, not on the first scan
    yield


app = FastAPI(title="GuardAI helper", lifespan=lifespan,
              docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def guard(request: Request, call_next):
    host = request.headers.get("host", "")
    host = host.rsplit(":", 1)[0] if ":" in host else host
    if host not in LOCAL_HOSTS:                       # blocks DNS-rebinding tricks
        return JSONResponse({"detail": "host not allowed"}, status_code=403)
    origin = request.headers.get("origin")
    if origin is not None and origin not in _allowed_origins():
        return JSONResponse({"detail": "origin not allowed"}, status_code=403)
    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > MAX_BODY_BYTES:
        return JSONResponse({"detail": "request too large"}, status_code=413)
    return await call_next(request)


app.add_middleware(                                   # added last so it also answers browser preflights
    CORSMiddleware,
    allow_origins=sorted(_allowed_origins()),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class ScanRequest(BaseModel):
    raw: str                           # the email, base64url (Gmail API) or standard base64
    use_llm: bool = False              # Gemini is opt-in: it sends the email text to Google


class SummaryOut(BaseModel):
    text: str
    method: str                        # "gemini" or "extractive"
    fallback_reason: Optional[str] = None


class ScanResponse(BaseModel):
    subject: str
    flagged: bool
    score: float
    rule_hits: List[str] = Field(default_factory=list)
    top_segment: str = ""              # only filled for flagged emails
    in_hidden_content: bool = False
    notes: List[str] = Field(default_factory=list)
    summary: Optional[SummaryOut] = None   # always None for flagged emails


def _decode_email(raw):
    s = "".join(raw.split()).replace("-", "+").replace("_", "/")
    s += "=" * (-len(s) % 4)                          # Gmail omits the padding
    try:
        data = base64.b64decode(s, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="raw is not valid base64")
    if not data:
        raise HTTPException(status_code=400, detail="empty email")
    return data


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/scan", response_model=ScanResponse)
def scan(req: ScanRequest):
    r = process_email(_decode_email(req.raw), use_llm=req.use_llm)
    summary = None
    if r.summary is not None:
        summary = SummaryOut(text=r.summary.text, method=r.summary.method,
                             fallback_reason=r.summary.fallback_reason)
    return ScanResponse(
        subject=r.subject or "",
        flagged=r.flagged,
        score=r.score,
        rule_hits=r.rule_hits,
        top_segment=r.top_segment[:300] if r.flagged else "",
        in_hidden_content=r.in_hidden_content,
        notes=r.notes,
        summary=summary,
    )