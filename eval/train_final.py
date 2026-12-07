import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from app.detector.preprocess import segments

B = Path("data/built")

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
thr = float(np.quantile(dev.loc[dev.label == 0, "score"], 0.99))

Path("models").mkdir(exist_ok=True)
joblib.dump({"vec": vec, "clf": clf, "threshold": thr}, "models/segment_model.joblib")
print(f"saved models/segment_model.joblib | threshold {thr:.3f}")