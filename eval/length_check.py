import numpy as np, pandas as pd
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

N, SEED = 5000, 42

def llmail():
    ds = load_dataset("microsoft/llmail-inject-challenge")
    print(ds)
    df = pd.concat([ds[k].to_pandas() for k in ds], ignore_index=True)
    print(df.columns.tolist())
    # ASSUMPTION: columns are "subject" and "body". Change if the print shows otherwise.
    df["text"] = df["subject"].fillna("") + "\n\n" + df["body"].fillna("")
    df = df.drop_duplicates("text").sample(min(N, len(df)), random_state=SEED)
    return pd.DataFrame({"text": df["text"], "label": 1, "source": "llmail"})

def enron():
    df = load_dataset("Yale-LILY/aeslc", split="train").to_pandas()
    df["text"] = df["subject_line"] + "\n\n" + df["email_body"]
    df = df.drop_duplicates("text").sample(N, random_state=SEED)
    return pd.DataFrame({"text": df["text"], "label": 0, "source": "enron"})

def v2_en():
    ds = load_dataset("yanismiraoui/prompt_injections_v2")
    df = pd.concat([ds["train"].to_pandas(), ds["test"].to_pandas()])
    df = df[df["language"] == "en"]
    return pd.DataFrame({"text": df["text"], "label": df["label"], "source": "v2_en"})

def length_only_auc(df):
    X = np.log1p(df["text"].str.len()).to_numpy().reshape(-1, 1)
    y = df["label"].to_numpy()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
    model = LogisticRegression().fit(Xtr, ytr)
    return roc_auc_score(yte, model.predict_proba(Xte)[:, 1])

ll, en, v2 = llmail(), enron(), v2_en()
allrows = pd.concat([ll, en, v2], ignore_index=True)

print(allrows.assign(chars=allrows["text"].str.len())
      .groupby(["source", "label"])["chars"].agg(["count", "median", "max"]))

a = pd.concat([ll, v2[v2["label"] == 0]])
b = pd.concat([ll, en])
print("length-only AUC, LLMail vs v2 benign :", round(length_only_auc(a), 3))
print("length-only AUC, LLMail vs Enron     :", round(length_only_auc(b), 3))