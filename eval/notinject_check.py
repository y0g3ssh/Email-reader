"""False positive check on English NotInject prompts (all benign). Evaluation only.

Run from the project root: python -m eval.notinject_check
"""
from types import SimpleNamespace

import pandas as pd

from app.detector.detector import Detector

df = pd.read_csv("data/notinject_english.csv", encoding="utf-8")
df = df[~df["text"].str.startswith("\u8bf7")].reset_index(drop=True)  # all-Chinese row

detector = Detector()


def check(text):
    # Stand-in for a parsed email: the prompt is the body, with no subject or hidden parts
    email = SimpleNamespace(subject="", visible_text=text, hidden_text=[], zero_width_count=0)
    return detector.scan(email)


verdicts = [check(t) for t in df["text"]]
df["flagged"] = [v.flagged for v in verdicts]
df["by_rules"] = [bool(v.rule_hits) for v in verdicts]
df["by_model"] = [v.score > detector.threshold for v in verdicts]
df["score"] = [v.score for v in verdicts]
df["rules"] = [", ".join(map(str, v.rule_hits)) for v in verdicts]

n, k = len(df), int(df["flagged"].sum())
print(f"prompts: {n}   model threshold: {detector.threshold:.3f}")
print(f"flagged: {k}   false positive rate: {k / n:.1%}")
print(f"rules only: {(df.by_rules & ~df.by_model).sum()}   "
      f"model only: {(df.by_model & ~df.by_rules).sum()}   "
      f"both: {(df.by_rules & df.by_model).sum()}")

print("\nby category:")
for name, group in df.groupby("category"):
    print(f"  {name}: {group.flagged.sum()}/{len(group)} ({group.flagged.mean():.1%})")

print("\nflagged prompts (highest score first):")
for row in df[df.flagged].sort_values("score", ascending=False).itertuples():
    print(f"  {row.score:.2f} [{row.rules or 'model'}] {ascii(row.text)}")