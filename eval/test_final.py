"""Held-out evaluation of the saved detector (rules + model). No training or tuning.

Run from the project root: python -m eval.test_final
"""
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from app.detector.detector import Detector

BUILT = Path("data/built")
FILES = ["test", "eval_real_llmail", "eval_v2_test", "eval_llmail_fp"]

detector = Detector()


def as_email(text):
    """Split 'Subject: ...' from the body; text without a subject is all body."""
    subject, body = "", text
    if text.startswith("Subject:"):
        head, _, body = text.partition("\n\n")
        subject = head[len("Subject:"):].strip()
    return SimpleNamespace(subject=subject, visible_text=body, hidden_text=[], zero_width_count=0)


def report(df, name):
    attack, benign = df[df.label == 1], df[df.label == 0]
    print(f"\n===== {name}: {len(attack)} attacks, {len(benign)} benign =====")
    for col, title in [("by_rules", "rules only"), ("by_model", "model only"), ("flagged", "full detector")]:
        tp, fp = int(attack[col].sum()), int(benign[col].sum())
        parts = [f"{title:14s}"]
        if len(attack):
            parts.append(f"recall {tp / len(attack):.3f} ({tp}/{len(attack)})")
        if len(benign):
            parts.append(f"false alarms {fp / len(benign):.3f} ({fp}/{len(benign)})")
        if len(attack) and len(benign):
            precision = tp / (tp + fp) if tp + fp else 0.0
            f1 = 2 * tp / (2 * tp + fp + len(attack) - tp)
            parts.append(f"precision {precision:.3f} | F1 {f1:.3f}")
        print(" | ".join(parts))


print(f"model threshold: {detector.threshold:.3f}")
for name in FILES:
    df = pd.read_parquet(BUILT / f"{name}.parquet").reset_index(drop=True)
    verdicts = [detector.scan(as_email(t)) for t in df["text"]]
    df["flagged"] = [v.flagged for v in verdicts]
    df["by_rules"] = [bool(v.rule_hits) for v in verdicts]
    df["by_model"] = [v.score > detector.threshold for v in verdicts]
    report(df, name)
    if "kind" in df.columns:
        print("\nshare flagged by kind (label 1 = recall, label 0 = false alarms):")
        print(df.groupby(["label", "kind"])["flagged"].agg(["mean", "count"]).round(3).to_string())