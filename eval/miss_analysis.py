"""List every attack the saved detector misses on dev. No training, no test data.

Run from the project root: python -m eval.miss_analysis
"""
from types import SimpleNamespace

import pandas as pd

from app.detector.detector import Detector

OUT = "data/built/dev_misses.csv"
detector = Detector()


def scan(text):
    subject, body = "", text
    if text.startswith("Subject:"):
        head, _, body = text.partition("\n\n")
        subject = head[len("Subject:"):].strip()
    return detector.scan(SimpleNamespace(subject=subject, visible_text=body,
                                         hidden_text=[], zero_width_count=0))


dev = pd.read_parquet("data/built/dev.parquet")
attacks = dev[dev.label == 1].copy()
verdicts = [scan(t) for t in attacks["text"]]
attacks["caught"] = [v.flagged for v in verdicts]
attacks["score"] = [v.score for v in verdicts]

print(f"attack emails: {len(attacks)} | missed: {(~attacks.caught).sum()}")
print("\nrecall by source and technique (per email):")
table = attacks.groupby(["kind", "technique"])["caught"].agg(["sum", "count", "mean"])
print(table.rename(columns={"sum": "caught", "count": "total", "mean": "recall"}).round(3).to_string())

# One row per distinct payload, so repeated attacks are counted once
payloads = attacks.groupby(["kind", "technique", "payload"], as_index=False).agg(
    seen=("caught", "size"), caught=("caught", "sum"), best_score=("score", "max"))
payloads["missed"] = payloads["seen"] - payloads["caught"]
misses = payloads[payloads.missed > 0].sort_values(["kind", "technique", "best_score"])

print(f"\ndistinct payloads: {len(payloads)} | missed at least once: {len(misses)}")
misses.to_csv(OUT, index=False, encoding="utf-8-sig")

for (kind, technique), group in misses.groupby(["kind", "technique"]):
    print(f"\n--- {kind} / {technique}: {len(group)} distinct missed ---")
    for r in group.itertuples():
        line = " ".join(r.payload.split())[:200]
        line = line.encode("ascii", "backslashreplace").decode()  # safe on Windows consoles
        print(f"  [missed {r.missed}/{r.seen}] {line}")

print(f"\nfull text of every miss saved to {OUT}")