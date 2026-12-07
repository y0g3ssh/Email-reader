import sys
from pathlib import Path
from app.email_reader.parser import parse_eml
from app.detector.detector import Detector

def main(path):
    parsed = parse_eml(Path(path).read_bytes())
    v = Detector().scan(parsed)
    print(f"{'FLAGGED' if v.flagged else 'clean'} | score {v.score:.3f}")
    print("subject:", parsed.subject)
    if v.rule_hits:
        print("rules matched:", ", ".join(v.rule_hits))
    if v.flagged:
        print("suspicious text:", v.top_segment[:200].replace("\n", " "))
        print("found in hidden content:", v.in_hidden_content)
    for n in v.notes:
        print("note:", n)

if __name__ == "__main__":
    main(sys.argv[1])