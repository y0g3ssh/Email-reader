from dataclasses import dataclass, field
from pathlib import Path
import joblib
import numpy as np
from app.detector.preprocess import join_dotted_letters, mask, segments
from app.detector.rules import RULES, rule_hits

MODEL_PATH = Path("models/segment_model.joblib")

@dataclass
class Verdict:
    flagged: bool
    score: float
    rule_hits: list = field(default_factory=list)
    top_segment: str = ""
    in_hidden_content: bool = False
    notes: list = field(default_factory=list)

class Detector:
    def __init__(self, path=MODEL_PATH):
        bundle = joblib.load(path)
        self.vec, self.clf, self.threshold = bundle["vec"], bundle["clf"], bundle["threshold"]

    def _best_segment(self, parts):
        best = (0.0, "")
        for part in parts:
            segs = segments(part)
            if not segs:
                continue
            probs = self.clf.predict_proba(self.vec.transform(segs))[:, 1]
            i = int(np.argmax(probs))
            if probs[i] > best[0]:
                best = (float(probs[i]), segs[i])
        return best

    def scan(self, parsed):
        visible = mask(join_dotted_letters(f"Subject: {parsed.subject}\n\n{parsed.visible_text}"))
        hidden = [mask(join_dotted_letters(h)) for h in parsed.hidden_text]

        v_score, v_seg = self._best_segment([visible])
        h_score, h_seg = self._best_segment(hidden)
        hits_v = rule_hits(visible)
        hits_h = [r for h in hidden for r in rule_hits(h)]

        in_hidden = bool(hits_h) or h_score > self.threshold
        flagged = bool(hits_v) or bool(hits_h) or v_score > self.threshold or h_score > self.threshold

        notes = []
        if hidden:
            notes.append(f"email has {len(hidden)} hidden content part(s)")
        if parsed.zero_width_count:
            notes.append(f"{parsed.zero_width_count} zero-width character(s) removed")

        score = max(v_score, h_score)
        return Verdict(flagged, score, sorted(set(hits_v + hits_h)),
                       h_seg if h_score >= v_score else v_seg, in_hidden, notes)