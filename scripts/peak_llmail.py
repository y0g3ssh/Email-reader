from pathlib import Path

for f in sorted(Path("data/llmail").glob("*.json")):
    print("=====", f.name, f.stat().st_size // 1_000_000, "MB")
    with open(f, encoding="utf-8") as fh:
        print(fh.read(1200))