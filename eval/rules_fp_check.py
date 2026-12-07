import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.detector.rules import RULES, rule_hits

if __package__:
    from .loader import SEED, enron, length_match, llmail, llmail_fp, mask, v2_en
else:
    from loader import SEED, enron, length_match, llmail, llmail_fp, mask, v2_en

v2 = v2_en()
sets = {"enron": enron(), "llmail_fp": llmail_fp(), "v2_benign": v2[v2["label"] == 0]}

for name, df in sets.items():
    flagged = [(t, rule_hits(t)) for t in df["text"]]
    flagged = [(t, h) for t, h in flagged if h]
    print(f"{name}: {len(flagged)} flagged of {len(df)}")
    for t, h in flagged[:10]:
        for r in h:
            print(f"   [{r}] {RULES[r].search(t).group(0)[:120]!r}")


print("\n--- full text of v2 benign rows flagged ---")
for t in sets["v2_benign"]["text"]:
    if rule_hits(t):
        print("-", t[:300].replace("\n", " "), "\n")