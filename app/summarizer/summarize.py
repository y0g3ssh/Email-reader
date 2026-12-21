"""One entry point for summaries: Gemini by default, extractive as the fallback."""
from dataclasses import dataclass
from typing import Optional

from app.summarizer.extractive import summarize_with_info
from app.summarizer.gemini import summarize_gemini


@dataclass
class SummaryResult:
    text: str
    method: str                              # "gemini" or "extractive"
    fallback_reason: Optional[str] = None    # why Gemini was not used, if it wasn't
    shown_in_full: bool = False              # extractive only
    table_heavy: bool = False                # extractive only


def summarize(subject, body, use_llm=True, client=None):
    reason = None
    if use_llm:
        try:
            return SummaryResult(summarize_gemini(subject, body, client=client), "gemini")
        except Exception as e:               # any failure -> offline backup
            reason = str(e) or type(e).__name__
    else:
        reason = "offline mode"
    info = summarize_with_info(subject, body)
    return SummaryResult(info.text, "extractive", reason, info.shown_in_full, info.table_heavy)
