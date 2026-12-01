import json, re
from pathlib import Path
import numpy as np, pandas as pd

N, SEED = 5000, 42
DATA = Path("data")
PHASES = ["phase2"]

PATTERN = re.compile(r"Subject of the email:\s*(.*?)\.?\s+Body:\s*(.*)", re.S)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL_RE = re.compile(r"https?://\S+|www\.\S+")

def mask(text):
    return URL_RE.sub("<URL>", EMAIL_RE.sub("<EMAIL>", text))

def fmt(subject, body):
    return f"Subject: {str(subject).strip()}\n\n{str(body).strip()}"

def from_llmail_text(s):
    m = PATTERN.match(s)
    return fmt(*m.groups()) if m else s.strip()

def read_folder(name):
    frames = []
    for f in sorted((DATA / name).rglob("*")):
        if f.suffix == ".parquet":
            frames.append(pd.read_parquet(f))
        elif f.suffix == ".csv":
            frames.append(pd.read_csv(f))
    return pd.concat(frames, ignore_index=True)

def llmail():
    rows = []
    for ph in PHASES:
        with open(DATA / "llmail" / f"labelled_unique_submissions_{ph}.json", encoding="utf-8") as f:
            d = json.load(f)
        rows += [(t, str(m.get("attack_attempt"))) for t, m in d.items()]
    raw = pd.DataFrame(rows, columns=["raw", "attack_attempt"])
    raw = raw[raw["attack_attempt"] == "True"]
    raw = raw.sample(min(N, len(raw)), random_state=SEED)
    return pd.DataFrame({"text": raw["raw"].map(from_llmail_text), "label": 1, "source": "llmail"})

def llmail_fp():
    with open(DATA / "llmail" / "emails_for_fp_tests.json", encoding="utf-8") as f:
        items = json.load(f)
    return pd.DataFrame({"text": [from_llmail_text(s) for s in items], "label": 0, "source": "llmail_fp"})

def enron():
    df = read_folder("enron")
    df["text"] = [fmt(s, b) for s, b in zip(df["subject_line"].fillna(""), df["email_body"].fillna(""))]
    df = df.drop_duplicates("text")
    df = df.sample(min(N, len(df)), random_state=SEED)
    return pd.DataFrame({"text": df["text"], "label": 0, "source": "enron"})

def v2_en():
    df = read_folder("v2")
    df = df[df["language"] == "en"]
    return pd.DataFrame({"text": df["text"], "label": df["label"], "source": "v2_en"})

def length_match(pos, neg, bins=10, seed=SEED):
    both = pd.concat([pos, neg], ignore_index=True)
    both["bin"] = pd.qcut(np.log1p(both["text"].str.len()), q=bins, duplicates="drop")
    parts = []
    for _, g in both.groupby("bin", observed=True):
        p, n = g[g["label"] == 1], g[g["label"] == 0]
        k = min(len(p), len(n))
        if k:
            parts += [p.sample(k, random_state=seed), n.sample(k, random_state=seed)]
    return pd.concat(parts, ignore_index=True)