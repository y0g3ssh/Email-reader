"""The whole flow in one place: parse -> detect -> summarise (clean emails only).

Used by the CLI now and by the browser-extension backend later.
Flagged emails are never passed to any summariser.
"""
from dataclasses import dataclass, field
from functools import lru_cache
from typing import List, Optional

from app.detector.detector import Detector
from app.email_reader.parser import parse_eml
from app.summarizer.summarize import SummaryResult, summarize


@dataclass
class PipelineResult:
    subject: str
    flagged: bool
    score: float
    rule_hits: List[str] = field(default_factory=list)
    top_segment: str = ""
    in_hidden_content: bool = False
    notes: List[str] = field(default_factory=list)
    summary: Optional[SummaryResult] = None      # None whenever the email is flagged


@lru_cache(maxsize=1)
def _default_detector():
    return Detector()                            # loads the models once, not per email


def process_email(raw, use_llm=True, client=None, detector=None):
    parsed = parse_eml(raw)
    v = (detector or _default_detector()).scan(parsed)
    result = PipelineResult(
        subject=parsed.subject,
        flagged=bool(v.flagged),
        score=v.score,
        rule_hits=list(v.rule_hits or []),
        top_segment=v.top_segment or "",
        in_hidden_content=bool(v.in_hidden_content),
        notes=list(v.notes or []),
    )
    if not result.flagged:
        # visible text only: hidden text is scanned above but never summarised or sent to Gemini
        result.summary = summarize(parsed.subject, parsed.visible_text, use_llm=use_llm, client=client)
    return result
