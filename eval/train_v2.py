"""Train a second model with data/extra_train.csv added, and compare it with the current one.

Uses train (fit) and dev (threshold + comparison) only. Never touches test and never overwrites
models/segment_model.joblib.

Run from the project root: python -m eval.train_v2
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from app.detector.preprocess import segments
from app.detector.rules import rule_hits

B = Path("data/built")
OLD_PATH = Path("models/segment_model.joblib")
NEW_PATH = Path("models/segment_model_v2.joblib")
SKIP_GROUPS = {"obfuscation"}  # needs the dotted-letter fix first


def seg_table(df):
    rows = []
    for i, r in enumerate(df.itertuples()):
        for s in segments(r.text):
            rows.append((i, s, int(r.label == 1 and len(s) >= 8 and s in r.payload)))
    return pd.DataFrame(rows, columns=["email", "seg", "seg_label"])


# ---- data ----
train = pd.read_parquet(B / "train.parquet")
dev = pd.read_parquet(B / "dev.parquet").reset_index(drop=True)
for d in (train, dev):
    d["payload"] = d["payload"].fillna("")
st, sd = seg_table(train), seg_table(dev)

extra = pd.read_csv("data/extra_train.csv", encoding="utf-8")
extra = extra[~extra["group"].isin(SKIP_GROUPS)].reset_index(drop=True)
# every 5th row inside each (label, group) is held back and never trained on
extra["pos"] = extra.groupby(["label", "group"]).cumcount()
extra["holdout"] = extra["pos"] % 5 == 4
ex_train, ex_hold = extra[~extra.holdout], extra[extra.holdout].reset_index(drop=True)
print(f"extra examples: {len(extra)} | trained on {len(ex_train)} | held back {len(ex_hold)} "
      f"(skipped groups: {sorted(SKIP_GROUPS)})")

# ---- train the new model ----
extra_segs = pd.DataFrame({"email": -1, "seg": ex_train["text"], "seg_label": ex_train["label"]})
all_segs = pd.concat([st, extra_segs], ignore_index=True)
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
    vec.fit_transform(all_segs["seg"]), all_segs["seg_label"])


def dev_scores(vec, clf):
    sd_scores = clf.predict_proba(vec.transform(sd["seg"]))[:, 1]
    tmp = sd.assign(score=sd_scores)
    return tmp.groupby("email")["score"].max().reindex(range(len(dev))).to_numpy()


new_scores = dev_scores(vec, clf)
new_thr = float(np.quantile(new_scores[dev.label.to_numpy() == 0], 0.99))
joblib.dump({"vec": vec, "clf": clf, "threshold": new_thr}, NEW_PATH)

old = joblib.load(OLD_PATH)
old_scores = dev_scores(old["vec"], old["clf"])
old_thr = float(old["threshold"])

# ---- compare on dev ----
dev["rule_flag"] = dev["text"].map(lambda t: bool(rule_hits(t)))
dev["old_model"] = old_scores > old_thr
dev["new_model"] = new_scores > new_thr
dev["old_both"] = dev["old_model"] | dev["rule_flag"]
dev["new_both"] = dev["new_model"] | dev["rule_flag"]
y = dev["label"].to_numpy()


def rates(flag):
    flag = flag.to_numpy()
    tp, fn = int(((y == 1) & flag).sum()), int(((y == 1) & ~flag).sum())
    fp, tn = int(((y == 0) & flag).sum()), int(((y == 0) & ~flag).sum())
    rec, fpr = tp / (tp + fn), fp / (fp + tn)
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return f"recall {rec:.3f} ({tp}/{tp + fn}) | false alarms {fpr:.3f} ({fp}/{fp + tn}) | F1 {f1:.3f}"


print(f"\nthresholds: old {old_thr:.3f} | new {new_thr:.3f}")
print("\n===== dev =====")
for label, col in [("old model only", "old_model"), ("new model only", "new_model"),
                   ("old model+rules", "old_both"), ("new model+rules", "new_both")]:
    print(f"{label:16s} {rates(dev[col])}")

attacks, benign = dev[dev.label == 1], dev[dev.label == 0]
print("\nrecall by source / technique, model+rules (old -> new):")
g = attacks.groupby(["kind", "technique"])[["old_both", "new_both"]].agg(["mean", "size"])
for (kind, tech), r in g.iterrows():
    print(f"  {kind:15s} {tech:20s} {r[('old_both', 'mean')]:.3f} -> {r[('new_both', 'mean')]:.3f}  (n={int(r[('old_both', 'size')])})")

print("\nfalse alarms by benign kind, model+rules (old -> new):")
g = benign.groupby("kind")[["old_both", "new_both"]].mean()
for kind, r in g.iterrows():
    print(f"  {kind:20s} {r['old_both']:.3f} -> {r['new_both']:.3f}")

# ---- held-back extra examples: neither model trained on these ----
print(f"\n===== held-back extra examples ({len(ex_hold)}) =====")
hold_rules = ex_hold["text"].map(lambda t: bool(rule_hits(t))).to_numpy()
for name, m, thr in [("old", old, old_thr), ("new", {"vec": vec, "clf": clf}, new_thr)]:
    p = m["clf"].predict_proba(m["vec"].transform(ex_hold["text"]))[:, 1]
    ex_hold[f"{name}_flag"] = (p > thr) | hold_rules
for label, title in [(1, "attacks caught"), (0, "harmless wrongly flagged")]:
    sub = ex_hold[ex_hold.label == label]
    print(f"{title:26s} old {sub.old_flag.sum()}/{len(sub)} | new {sub.new_flag.sum()}/{len(sub)}")
print("by group (old -> new, label 1 = attacks caught, label 0 = false alarms):")
for (label, group), s in ex_hold.groupby(["label", "group"]):
    print(f"  label {label} {group:10s} {s.old_flag.sum()}/{len(s)} -> {s.new_flag.sum()}/{len(s)}")

print(f"\nsaved {NEW_PATH}")