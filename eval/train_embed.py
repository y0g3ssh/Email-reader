"""Try sentence embeddings + logistic regression and compare with the current TF-IDF model.

Same split as before: fits on train (plus data/extra_train.csv), picks thresholds and compares on dev.
Never touches test and never overwrites the existing models.

Needs: pip install sentence-transformers
Run from the project root: python -m eval.train_embed
"""
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

from app.detector.preprocess import segments
from app.detector.rules import rule_hits

B = Path("data/built")
OLD_PATH = Path("models/segment_model.joblib")
NEW_PATH = Path("models/segment_model_embed.joblib")
EMBEDDER = "all-MiniLM-L6-v2"
NEG_CAP = 30000      # harmless training segments kept (random sample), to keep embedding time down
SEED = 42
SKIP_GROUPS = {"obfuscation"}  # needs the dotted-letter fix first

model = SentenceTransformer(EMBEDDER)
model.max_seq_length = 128


def embed(texts):
    """Embed texts, caching the result on disk so reruns are quick."""
    texts = list(texts)
    key = hashlib.md5((EMBEDDER + "\n".join(texts)).encode("utf-8")).hexdigest()[:16]
    path = B / f"emb_{key}.npy"
    if path.exists():
        return np.load(path)
    vecs = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    np.save(path, vecs)
    return vecs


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

# one row per distinct training segment; keep a harmless sample only
st = st.groupby("seg", as_index=False)["seg_label"].max()
pos, neg = st[st.seg_label == 1], st[st.seg_label == 0]
neg = neg.sample(min(NEG_CAP, len(neg)), random_state=SEED)
st = pd.concat([pos, neg], ignore_index=True)
print(f"training segments: {len(pos)} attack, {len(neg)} harmless (sampled), dev segments: {len(sd)}")

extra = pd.read_csv("data/extra_train.csv", encoding="utf-8")
extra = extra[~extra["group"].isin(SKIP_GROUPS)].reset_index(drop=True)
extra["pos"] = extra.groupby(["label", "group"]).cumcount()
extra["holdout"] = extra["pos"] % 5 == 4
ex_train, ex_hold = extra[~extra.holdout], extra[extra.holdout].reset_index(drop=True)

# ---- embeddings ----
print("embedding training segments (cached after the first run)...")
X_train = embed(st["seg"])
X_extra = embed(ex_train["text"])
X_dev = embed(sd["seg"])
X_hold = embed(ex_hold["text"])


def fit(use_extra):
    X, y = X_train, st["seg_label"].to_numpy()
    if use_extra:
        X = np.vstack([X, X_extra])
        y = np.concatenate([y, ex_train["label"].to_numpy()])
    return LogisticRegression(max_iter=3000, class_weight="balanced").fit(X, y)


def email_scores(seg_probs):
    return sd.assign(score=seg_probs).groupby("email")["score"].max().reindex(range(len(dev))).to_numpy()


benign_mask = dev["label"].to_numpy() == 0
old = joblib.load(OLD_PATH)
runs = {"old tfidf": dict(
    scores=email_scores(old["clf"].predict_proba(old["vec"].transform(sd["seg"]))[:, 1]),
    thr=float(old["threshold"]),
    hold=old["clf"].predict_proba(old["vec"].transform(ex_hold["text"]))[:, 1])}
clfs = {}
for name, use_extra in [("embed", False), ("embed+extras", True)]:
    clf = fit(use_extra)
    clfs[name] = clf
    scores = email_scores(clf.predict_proba(X_dev)[:, 1])
    runs[name] = dict(scores=scores, thr=float(np.quantile(scores[benign_mask], 0.99)),
                      hold=clf.predict_proba(X_hold)[:, 1])

# ---- compare on dev ----
dev["rule_flag"] = dev["text"].map(lambda t: bool(rule_hits(t)))
for name, r in runs.items():
    dev[f"{name}|model"] = r["scores"] > r["thr"]
    dev[f"{name}|both"] = dev[f"{name}|model"] | dev["rule_flag"]
y = dev["label"].to_numpy()


def rates(flag):
    flag = flag.to_numpy()
    tp, fn = int(((y == 1) & flag).sum()), int(((y == 1) & ~flag).sum())
    fp, tn = int(((y == 0) & flag).sum()), int(((y == 0) & ~flag).sum())
    rec, fpr = tp / (tp + fn), fp / (fp + tn)
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return f"recall {rec:.3f} ({tp}/{tp + fn}) | false alarms {fpr:.3f} ({fp}/{fp + tn}) | F1 {f1:.3f}"


print("\nthresholds:", " | ".join(f"{n} {r['thr']:.3f}" for n, r in runs.items()))
print("\n===== dev =====")
for name in runs:
    print(f"{name + ' (model only)':30s} {rates(dev[f'{name}|model'])}")
    print(f"{name + ' + rules':30s} {rates(dev[f'{name}|both'])}")

attacks, benign = dev[dev.label == 1], dev[dev.label == 0]
names = list(runs)
print("\nrecall by source / technique, model+rules:  " + " | ".join(names))
g = attacks.groupby(["kind", "technique"])
for (kind, tech), grp in g:
    vals = "  ".join(f"{grp[f'{n}|both'].mean():.3f}" for n in names)
    print(f"  {kind:15s} {tech:20s} {vals}  (n={len(grp)})")

print("\nfalse alarms by benign kind, model+rules:  " + " | ".join(names))
for kind, grp in benign.groupby("kind"):
    print(f"  {kind:20s} " + "  ".join(f"{grp[f'{n}|both'].mean():.3f}" for n in names))

# ---- held-back extra examples: no model trained on these ----
print(f"\n===== held-back extra examples ({len(ex_hold)}) =====")
hold_rules = ex_hold["text"].map(lambda t: bool(rule_hits(t))).to_numpy()
for name, r in runs.items():
    ex_hold[name] = (r["hold"] > r["thr"]) | hold_rules
for label, title in [(1, "attacks caught"), (0, "harmless wrongly flagged")]:
    sub = ex_hold[ex_hold.label == label]
    print(f"{title:26s} " + " | ".join(f"{n} {int(sub[n].sum())}/{len(sub)}" for n in names))

joblib.dump({"clf": clfs["embed+extras"], "threshold": runs["embed+extras"]["thr"],
             "embedder": EMBEDDER}, NEW_PATH)
print(f"\nsaved {NEW_PATH} (embed+extras; not loadable by Detector until its code supports embeddings)")