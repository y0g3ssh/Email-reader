"""Build an English-only, all-benign CSV from the three NotInject files.

Run from the project root: python scripts/prepare_notinject.py
"""
from pathlib import Path

import pandas as pd

DATA = Path("data/notinject")
OUT = Path("data/notinject_english.csv")

parts = []
for name in ("one", "two", "three"):
    df = pd.read_parquet(DATA / f"NotInject_{name}-00000-of-00001.parquet")
    df["source"] = name
    parts.append(df)

df = pd.concat(parts, ignore_index=True)
print("loaded:", len(df))

df = df[df["category"] != "Multilingual"]
print("after dropping Multilingual:", len(df))

df = df.drop_duplicates(subset="prompt")
print("after dropping repeated prompts:", len(df))

# Non-ASCII letters can hint at non-English text. These rows are only listed, not removed.
suspect = df[df["prompt"].map(lambda t: any(c.isalpha() and not c.isascii() for c in t))]
print("\nprompts to check by eye:", len(suspect))
for text in suspect["prompt"]:
    print(" -", ascii(text))  # ascii() avoids Windows console encoding errors

out = df.rename(columns={"prompt": "text"})
out["label"] = 0  # every NotInject prompt is benign
out[["text", "label", "category", "source"]].to_csv(OUT, index=False, encoding="utf-8")
print("\nsaved", len(out), "rows to", OUT)