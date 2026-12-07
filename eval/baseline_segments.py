import re
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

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
            y = int(r.label == 1 and len(s) >= 8 and s in r.payload)
            rows.append((i, int(r.label), s, y))
    return pd.DataFrame(rows, columns=["email", "email_label", "seg", "seg_label"])

train = pd.read_parquet(B / "train.parquet")
dev = pd.read_parquet(B / "dev.parquet").reset_index(drop=True)
for d in (train, dev):
    d["payload"] = d["payload"].fillna("")
st, sd = seg_table(train), seg_table(dev)
print("train segments:", len(st), "| attack segments:", int(st.seg_label.sum()))
print("median segment length by label:\n", st.groupby("seg_label")["seg"].apply(lambda s: s.str.len().median()).to_string())

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(vec.fit_transform(st["seg"]), st["seg_label"])

sd["score"] = clf.predict_proba(vec.transform(sd["seg"]))[:, 1]
dev["score"] = sd.groupby("email")["score"].max().reindex(range(len(dev))).to_numpy()

y = dev["label"].to_numpy()
thr = np.quantile(dev.loc[dev.label == 0, "score"], 0.99)
dev["flag"] = dev["score"] > thr
print(f"\ndev AUC {roc_auc_score(y, dev['score']):.3f} | threshold {thr:.3f}")
print(f"recall {dev.loc[dev.label == 1, 'flag'].mean():.3f} (n={int((y == 1).sum())})")

print("\nrecall by attack source:")
print(dev[dev.label == 1].groupby("kind")["flag"].agg(["mean", "count"]).to_string())
print("\nflag rate by benign kind (threshold set on dev, so overall is about 1% by design):")
print(dev[dev.label == 0].groupby("kind")["flag"].agg(["mean", "count"]).to_string())

names = np.array(vec.get_feature_names_out())
order = np.argsort(clf.coef_[0])
print("\ntop benign features:", list(names[order[:25]]))
print("top attack features:", list(names[order[-25:]][::-1]))

print("\n--- 5 missed attacks (their payload) ---")
for p in dev[(dev.label == 1) & ~dev.flag].head(5)["payload"]:
    print("-", p[:200].replace("\n", " "))

def report(y, flag, name):
    tp = int(((y == 1) & flag).sum()); fn = int(((y == 1) & ~flag).sum())
    fp = int(((y == 0) & flag).sum()); tn = int(((y == 0) & ~flag).sum())
    recall = tp / (tp + fn)
    fpr = fp / (fp + tn)
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * recall / (prec + recall) if prec + recall else 0.0
    print(f"{name:28s} recall {recall:.3f} ({tp}/{tp+fn}) | false alarms {fpr:.3f} ({fp}/{fp+tn}) "
          f"| precision {prec:.3f} | F1 {f1:.3f}")

print("\n===== metrics on dev at different thresholds =====")
y_arr = dev["label"].to_numpy()
score = dev["score"].to_numpy()
for target in [0.005, 0.01, 0.02, 0.05]:
    t = np.quantile(score[y_arr == 0], 1 - target)
    report(y_arr, score > t, f"target false alarms {target:.1%}")