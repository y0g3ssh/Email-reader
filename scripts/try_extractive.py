import argparse, random, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from loader import enron
from app.summarizer.extractive import summarize_with_info, debug_stats

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--min-chars", type=int, default=0)
ap.add_argument("--max-chars", type=int, default=100000)
ap.add_argument("--debug", action="store_true")
args = ap.parse_args()

rows = []
for t in enron()["text"].tolist():
    head, _, body = t.partition("\n\n")
    subject = head.removeprefix("Subject:").strip()
    if args.min_chars <= len(body) <= args.max_chars:
        rows.append((subject, body))

random.Random(args.seed).shuffle(rows)
rows = rows[: args.n]

out = []
for i, (subject, body) in enumerate(rows, 1):
    info = summarize_with_info(subject, body)
    flat = " ".join(body.split())
    print(f"\n[{i}] SUBJECT: {subject}  ({len(body)} chars)")
    print("BODY START:", flat[:400] + ("…" if len(flat) > 400 else ""))
    print("SUMMARY   :", info.text + ("   [short email, shown in full]" if info.shown_in_full else ""))
    if args.debug:
        share, ntok = debug_stats(body)
        print(f"[stats] digit-token share {share:.2f} over {ntok} tokens | summary {len(info.text)} chars")
    out.append({"subject": subject, "body_chars": len(body), "summary": info.text,
                "summary_chars": len(info.text), "shown_in_full": info.shown_in_full, "ok": ""})

Path("data").mkdir(exist_ok=True)
pd.DataFrame(out).to_csv("data/extractive_review.csv", index=False)
print(f"\nSaved {len(out)} rows to data/extractive_review.csv (fill the 'ok' column: yes / partial / no)")