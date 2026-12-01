from pathlib import Path
import pandas as pd

for f in sorted(Path("data").rglob("*")):
    if f.suffix not in (".csv", ".parquet"):
        continue
    df = pd.read_csv(f) if f.suffix == ".csv" else pd.read_parquet(f)
    print("=====", f, df.shape)
    print(df.columns.tolist())
    print(df.head(3).to_string(max_colwidth=120))
    print()