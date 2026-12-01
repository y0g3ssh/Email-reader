from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

B = Path("data/built")
train, dev = pd.read_parquet(B / "train.parquet"), pd.read_parquet(B / "dev.parquet")

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
clf = LogisticRegression(max_iter=1000).fit(vec.fit_transform(train["text"]), train["label"])

p = clf.predict_proba(vec.transform(dev["text"]))[:, 1]
y = dev["label"].to_numpy()
thr = np.quantile(p[y == 0], 0.99)            # threshold giving about 1% false alarms on dev
flag = p > thr
print(f"dev AUC {roc_auc_score(y, p):.3f} | threshold {thr:.3f}")
print(f"recall {flag[y == 1].mean():.3f} (n={int((y == 1).sum())}) | "
      f"false alarms {flag[y == 0].mean():.3f} (n={int((y == 0).sum())})")

dev = dev.assign(flag=flag)
print("\nrecall by attack source:")
print(dev[dev.label == 1].groupby("kind")["flag"].agg(["mean", "count"]).to_string())
print("\nrecall by v2 technique:")
v2 = dev[dev.kind == "wrapped_v2"]
print(v2.groupby("technique")["flag"].agg(["mean", "count"]).to_string())
print("\nfalse alarm rate by benign kind:")
print(dev[dev.label == 0].groupby("kind")["flag"].agg(["mean", "count"]).to_string())

names = np.array(vec.get_feature_names_out())
order = np.argsort(clf.coef_[0])
print("\ntop benign features:", list(names[order[:25]]))
print("top attack features:", list(names[order[-25:]][::-1]))

print("\n--- 5 missed attacks ---")
for t in dev[(dev.label == 1) & ~dev.flag].head(5)["text"]:
    print("-", t[:250].replace("\n", " "))
print("\n--- 5 false alarms ---")
for t in dev[(dev.label == 0) & dev.flag].head(5)["text"]:
    print("-", t[:250].replace("\n", " "))