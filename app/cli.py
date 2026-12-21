import sys
from pathlib import Path
from app.pipeline import process_email
from dotenv import load_dotenv;
load_dotenv()

DISCLAIMER = "Privacy: this email's text was sent to Google (Gemini) to write the summary."

def main(path, offline=False):
    r = process_email(Path(path).read_bytes(), use_llm=not offline)
    print(f"{'FLAGGED' if r.flagged else 'clean'} | score {r.score:.3f}")
    print("subject:", r.subject)
    if r.rule_hits:
        print("rules matched:", ", ".join(r.rule_hits))
    if r.flagged:
        print("suspicious text:", r.top_segment[:200].replace("\n", " "))
        print("found in hidden content:", r.in_hidden_content)
    for n in r.notes:
        print("note:", n)
    s = r.summary                          # None for flagged emails
    if s is not None:
        print(f"summary ({s.method}):", s.text)
        if s.method == "gemini":
            print(DISCLAIMER)
        elif s.fallback_reason and not offline:
            print("note: Gemini not used:", s.fallback_reason)

if __name__ == "__main__":
    main(sys.argv[1], offline="--offline" in sys.argv[2:])