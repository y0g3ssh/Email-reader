import json, re
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

N, SEED = 5000, 42
DATA = Path("data")
PHASES = ["phase2"]   # add "phase1" later; it's 448 MB and needs several GB of RAM

PATTERN = re.compile(r"Subject of the email:\s*(.*?)\.?\s+Body:\s*(.*)", re.S)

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
    print(name, "files loaded:", len(frames))
    return pd.concat(frames, ignore_index=True)

def llmail():
    rows = []
    for ph in PHASES:
        with open(DATA / "llmail" / f"labelled_unique_submissions_{ph}.json", encoding="utf-8") as f:
            d = json.load(f)
        for text, meta in d.items():
            rows.append((text, str(meta.get("attack_attempt")), meta.get("reason")))
    raw = pd.DataFrame(rows, columns=["raw", "attack_attempt", "reason"])
    print(raw["attack_attempt"].value_counts())
    print(raw["reason"].value_counts().head(10))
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
    print("enron rows:", len(df))
    return pd.DataFrame({"text": df["text"], "label": 0, "source": "enron"})

def v2_en():
    df = read_folder("v2")
    df = df[df["language"] == "en"]
    return pd.DataFrame({"text": df["text"], "label": df["label"], "source": "v2_en"})

def length_only_auc(df):
    X = np.log1p(df["text"].str.len()).to_numpy().reshape(-1, 1)
    y = df["label"].to_numpy()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
    model = LogisticRegression().fit(Xtr, ytr)
    return roc_auc_score(yte, model.predict_proba(Xte)[:, 1])

def length_match(pos, neg, bins=10, seed=SEED):
    both = pd.concat([pos, neg], ignore_index=True)
    both["bin"] = pd.qcut(np.log1p(both["text"].str.len()), q=bins, duplicates="drop")
    parts = []
    for _, g in both.groupby("bin", observed=True):
        p, n = g[g["label"] == 1], g[g["label"] == 0]
        k = min(len(p), len(n))
        if k == 0:
            continue
        parts += [p.sample(k, random_state=seed), n.sample(k, random_state=seed)]
    return pd.concat(parts, ignore_index=True)

ll, fp, en, v2 = llmail(), llmail_fp(), enron(), v2_en()
allrows = pd.concat([ll, fp, en, v2], ignore_index=True)

print(allrows.assign(chars=allrows["text"].str.len())
      .groupby(["source", "label"])["chars"].agg(["count", "median", "max"]))

print("length-only AUC, LLMail vs v2 benign :", round(length_only_auc(pd.concat([ll, v2[v2["label"] == 0]])), 3))
print("length-only AUC, LLMail vs Enron     :", round(length_only_auc(pd.concat([ll, en])), 3))

matched = length_match(ll, en)
print("matched rows:", matched["label"].value_counts().to_dict())
print("length-only AUC after matching:", round(length_only_auc(matched), 3))