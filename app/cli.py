import sys
from pathlib import Path
from app.email_reader.parser import parse_eml
from app.detector.detector import Detector
from app.summarizer.summarize import summarize

from dotenv import load_dotenv;
load_dotenv()

DISCLAIMER = "Privacy: this email's text was sent to Google (Gemini) to write the summary."

def main(path, offline=False):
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
    if not v.flagged:                      # flagged emails are never summarised
        s = summarize(parsed.subject, parsed.visible_text, use_llm=not offline)   # CHECK: field name for the body text
        print(f"summary ({s.method}):", s.text)
        if s.method == "gemini":
            print(DISCLAIMER)
        elif s.fallback_reason and not offline:
            print("note: Gemini not used:", s.fallback_reason)

if __name__ == "__main__":
    main(sys.argv[1], offline="--offline" in sys.argv[2:])