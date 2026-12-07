import re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from app.detector.rules import RULES, rule_hits

B = Path("data/built")
SENT = re.compile(r"(?<=[.!?])\s+")

def segments(text):
    out = []
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        out += [s.strip() for s in SENT.split(para) if s.strip()] if len(para) > 300 else [para]
    return out

def seg_table(df):
    rows = []
    for i, r in enumerate(df.itertuples()):
        for s in segments(r.text):
            rows.append((i, s, int(r.label == 1 and len(s) >= 8 and s in r.payload)))
    return pd.DataFrame(rows, columns=["email", "seg", "seg_label"])

train = pd.read_parquet(B / "train.parquet")
dev = pd.read_parquet(B / "dev.parquet").reset_index(drop=True)
for d in (train, dev):
    d["payload"] = d["payload"].fillna("")
st, sd = seg_table(train), seg_table(dev)

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(vec.fit_transform(st["seg"]), st["seg_label"])
sd["score"] = clf.predict_proba(vec.transform(sd["seg"]))[:, 1]
dev["score"] = sd.groupby("email")["score"].max().reindex(range(len(dev))).to_numpy()

y = dev["label"].to_numpy()
thr = np.quantile(dev.loc[dev.label == 0, "score"], 0.99)
dev["model_flag"] = dev["score"] > thr
dev["hits"] = dev["text"].map(rule_hits)
dev["rule_flag"] = dev["hits"].map(len) > 0
dev["both_flag"] = dev["model_flag"] | dev["rule_flag"]

def report(flag, name):
    flag = flag.to_numpy()
    tp, fn = int(((y == 1) & flag).sum()), int(((y == 1) & ~flag).sum())
    fp, tn = int(((y == 0) & flag).sum()), int(((y == 0) & ~flag).sum())
    rec, fpr = tp / (tp + fn), fp / (fp + tn)
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    print(f"{name:14s} recall {rec:.3f} ({tp}/{tp+fn}) | false alarms {fpr:.3f} ({fp}/{fp+tn}) | precision {prec:.3f} | F1 {f1:.3f}")

print("===== dev: model vs rules vs both =====")
report(dev["model_flag"], "model only")
report(dev["rule_flag"], "rules only")
report(dev["both_flag"], "model + rules")

print("\nrecall by attack source (model / rules / both):")
a = dev[dev.label == 1]
print(a.groupby("kind")[["model_flag", "rule_flag", "both_flag"]].mean().round(3).to_string())

print("\nfalse alarm rate by benign kind (model / rules / both):")
n = dev[dev.label == 0]
print(n.groupby("kind")[["model_flag", "rule_flag", "both_flag"]].mean().round(3).to_string())

print("\nper rule: hits on attacks / hits on benign")
for name in RULES:
    print(f"{name:16s} {int(a['hits'].map(lambda h: name in h).sum()):4d} / {int(n['hits'].map(lambda h: name in h).sum()):3d}")

print("\n--- benign emails that triggered a rule (rule: matched text) ---")
for t, h in n[n.rule_flag][["text", "hits"]].head(8).itertuples(index=False):
    for name in h:
        print(f"[{name}]", RULES[name].search(t).group(0)[:120].replace("\n", " "))

print("\n--- attacks still missed by model + rules (payload) ---")
for p in a[~a.both_flag].head(8)["payload"]:
    print("-", p[:160].replace("\n", " "))