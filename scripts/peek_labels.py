import json, random

with open("data/llmail/labelled_unique_submissions_phase2.json", encoding="utf-8") as f:
    d = json.load(f)

random.seed(0)
for label in ["False", "True"]:
    for reason in ["judge", "api_triggered"]:
        items = [(k, v) for k, v in d.items()
                 if str(v.get("attack_attempt")) == label and v.get("reason") == reason]
        print(f"\n##### attack_attempt={label} reason={reason}: {len(items)} rows")
        for k, v in random.sample(items, min(3, len(items))):
            print("-", k[:400].replace("\n", " "), "\n")