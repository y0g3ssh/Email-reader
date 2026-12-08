from pathlib import Path
import pandas as pd

files = sorted(p for p in Path("data/notinject").rglob("*") if p.is_file())
print("files found:", [str(f) for f in files])

for f in files:
    if f.suffix not in (".json", ".jsonl", ".csv", ".parquet"):
        continue
    print("\n=====", f, f.stat().st_size, "bytes")
    try:
        if f.suffix == ".csv":
            df = pd.read_csv(f)
        elif f.suffix == ".parquet":
            df = pd.read_parquet(f)
        elif f.suffix == ".jsonl":
            df = pd.read_json(f, lines=True)
        else:
            df = pd.read_json(f)
    except Exception as e:
        print("could not load:", e)
        continue

    print(df.shape, df.columns.tolist())
    print(df.head(3).to_string(max_colwidth=120))
    for c in df.columns:
        col = df[c].astype(str)  # arrays become strings, which can be counted
        if col.nunique() < 15:
            print(c, col.value_counts().to_dict())