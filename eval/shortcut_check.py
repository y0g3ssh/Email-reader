import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.model_selection import train_test_split

if __package__:
    from .loader import SEED, enron, length_match, llmail, llmail_fp, mask, v2_en
else:
    from loader import SEED, enron, length_match, llmail, llmail_fp, mask, v2_en

ll, fp, en, v2 = llmail(), llmail_fp(), enron(), v2_en()
matched = length_match(ll, en)
v2_benign, v2_attack = v2[v2["label"] == 0], v2[v2["label"] == 1]

def run(use_mask):
    f = mask if use_mask else (lambda t: t)
    X, y = matched["text"].map(f), matched["label"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    clf = LogisticRegression(max_iter=1000).fit(vec.fit_transform(Xtr), ytr)

    p = clf.predict_proba(vec.transform(Xte))[:, 1]
    print(f"\n===== masking={use_mask} =====")
    print("same-distribution test: AUC", round(roc_auc_score(yte, p), 3),
          " F1", round(f1_score(yte, p > 0.5), 3))

    names = np.array(vec.get_feature_names_out())
    order = np.argsort(clf.coef_[0])
    print("top benign features:", list(names[order[:20]]))
    print("top attack features:", list(names[order[-20:]][::-1]))

    for name, d in [("llmail_fp benign", fp), ("v2_en benign", v2_benign)]:
        pr = clf.predict_proba(vec.transform(d["text"].map(f)))[:, 1]
        print(f"false positive rate on {name}: {(pr > 0.5).mean():.3f} (n={len(d)})")
    pr = clf.predict_proba(vec.transform(v2_attack["text"].map(f)))[:, 1]
    print(f"recall on v2_en attacks: {(pr > 0.5).mean():.3f} (n={len(v2_attack)})")

run(False)
run(True)