import re
from dataclasses import dataclass
from app.summarizer.sanitize import sanitize_summary

STOP = set("""the and for that this with you your are was were have has had not but from they will would
could should can our out about into them then than there their what when which who how all any been being
its just also more some such only over very per via please thanks thank hello dear regards best""".split())

GREETING = re.compile(
    r"^\s*(?:(?:hi|hello|hey|dear)\b(?:\s+[\w.'-]+){0,3}"
    r"|good\s+(?:morning|afternoon|evening)(?:\s+[\w.'-]+){0,3})\s*[,:!]?\s*$", re.I)
CLOSING = re.compile(
    r"^\s*(?:thanks|thank you|many thanks|regards|best regards|kind regards|warm regards|best|"
    r"sincerely|cheers|yours (?:sincerely|truly))\s*[,.!]?\s*$", re.I)
CUT = re.compile(
    r"^\s*(?:--\s*|-{2,}\s*(?:original message|forwarded (?:by|message)).*|on .{0,200} wrote:\s*)$", re.I)
URL = re.compile(r"(?:https?://|www\.)\S+", re.I)

MONTHS = ("jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
          "sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?")
DAYS = ("mon(?:day)?|tue(?:s(?:day)?)?|wed(?:nesday)?|thu(?:r(?:s(?:day)?)?)?|fri(?:day)?|"
        "sat(?:urday)?|sun(?:day)?|tomorrow|today|tonight")
DATEISH = re.compile(
    r"\b\d{1,2}:\d{2}\b|\b\d{1,2}\s?(?:am|pm)\b|\b(?:" + MONTHS + r")\b\.?\s+\d{1,2}\b|\b(?:" + DAYS +
    r")\b|\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b|[$€£]\s?\d", re.I)
EVENT = re.compile(
    r"\b(will be|is scheduled|are scheduled|scheduled for|effective|launch(?:ed|es)?|deadline|"
    r"due (?:by|on)|no later than|begins?|starting|takes place)\b", re.I)
NUMBER = re.compile(r"\b\d+\b")
HAS_DIGIT = re.compile(r"\d")
ACTION = re.compile(
    r"\b(please|need(?:s|ed)?|must|required|deadline|due|urgent|asap|reminder|confirm|review|approve|"
    r"approval|submit|attend|scheduled?|meeting|call|reply|respond|send|attached|invoice|payment|"
    r"update|action)\b", re.I)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
LABEL_SPLIT = re.compile(r"(?<=\S)\s+(?=[A-Z]{3,12}(?: [A-Z]{2,12})?:\s)")   # DATE: ... TIME: ... PLACE: ...

# sentence-splitter protection: dots in these must not end a sentence
ABBREV_TITLES = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt|Inc|Ltd|Corp|Co|No|Nos|Fig|Dept|Gen|Gov|Sen|Rep|Lt|Col|Capt|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.")
ABBREV_LOWER = re.compile(r"\b(?:approx|etc|vs|est|incl)\.")
ABBREV_DOTTED = re.compile(r"\b(?:e\.g|i\.e)\.|\b[ap]\.m\.", re.I)
INITIAL = re.compile(r"\b[A-Z]\.(?=\s+[A-Z])")

QP_HEX = re.compile(r"=([0-9A-F]{2})")
SEPARATORS = re.compile(r"(?:=\s*){3,}|[-_*~#=]{4,}|(?:[*~]\s*){6,}")
LONE_QMARK = re.compile(r"(?:(?<=\s)|^)\?+(?=\s|$)", re.M)
LONE_EQUALS = re.compile(r"(?:(?<=\s)|^)=(?=\s|$)", re.M)

# sentences that only make sense with the sentence before them
DANGLING = re.compile(
    r"^(?:this|that|these|those|his|her|their|its|it|they|he|she|them|as a result|on this|on that|"
    r"also|however|but|and|therefore|thus|additionally|similarly|in addition|because of|otherwise|then|so)\b",
    re.I)

DATA_NOTE = "(mostly data or table content; open the email to read it)"

@dataclass
class ExtractiveSummary:
    text: str
    shown_in_full: bool          # True when nothing was cut (short email)
    table_heavy: bool = False    # True when the email is mostly numbers or table content

TABLE_PREFIX = "(table-heavy email) "
def _stem(w):
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w

def _words(text):
    return {_stem(w) for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in STOP}

def _clean_qp(text):
    """Undo leftover quoted-printable encoding when the text clearly has it (this dataset only)."""
    if len(QP_HEX.findall(text)) < 2:
        return text
    text = re.sub(r"=\r?\n", "", text)
    def repl(m):
        v = int(m.group(1), 16)
        if v in (0x09, 0x20):
            return " "
        if v < 0x20:
            return ""
        return bytes([v]).decode("cp1252", errors="ignore")
    text = QP_HEX.sub(repl, text)
    text = re.sub(r"(?<=\S)=(?=\s)", "", text)        # stray soft-break marks glued to words
    return LONE_EQUALS.sub("", text)                  # lone '=' tokens

def _clean_body(body):
    lines = body.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    kept = []
    for i, line in enumerate(lines):
        if CUT.match(line):
            break
        if line.lstrip().startswith(">"):
            continue
        if CLOSING.match(line):
            if len(lines) - i - 1 <= 8:
                break
            continue
        if GREETING.match(line):
            continue
        kept.append(line)
    paras = re.split(r"\n\s*\n", "\n".join(kept))
    paras = [p for p in paras
             if not (re.search(r"confidential", p, re.I) and re.search(r"intended|recipient", p, re.I))]
    return "\n\n".join(paras).strip()

def _strip_junk(text):
    text = SEPARATORS.sub(" ", text)
    text = LONE_QMARK.sub(" ", text)
    return re.sub(r"[ \t]+", " ", text)

def data_stats(text):
    tokens = text.split()
    if not tokens:
        return 0.0, 0
    return sum(1 for t in tokens if HAS_DIGIT.search(t)) / len(tokens), len(tokens)

def _is_data_heavy(text):
    share, n = data_stats(text)
    if n < 30:
        return False
    return share > 0.4 or (n > 700 and share > 0.3)

def debug_stats(body):
    raw = _clean_qp(body or "")
    return data_stats(_strip_junk(_clean_body(raw) or raw))

def _protect(text):
    for rx in (ABBREV_TITLES, ABBREV_LOWER, ABBREV_DOTTED, INITIAL):
        text = rx.sub(lambda m: m.group(0).replace(".", "\u0001"), text)
    return text

def _sentences(text):
    text = text.replace("\u0001", "")
    out = []
    for para in re.split(r"\n\s*\n", text):
        para = re.sub(r"\n(?!\s*(?:[-*•]|\d+[.)])\s)", " ", para.strip())
        para = _protect(para)
        for line in para.split("\n"):
            for s in SENT_SPLIT.split(line):
                for piece in LABEL_SPLIT.split(s):
                    piece = re.sub(r"\s+", " ", piece).replace("\u0001", ".").strip()
                    if piece:
                        out.append(piece)
    return out

def _score(i, n, sentence, subject_words):
    words, tokens = _words(sentence), sentence.split()
    score = {0: 1.5, 1: 0.75, 2: 0.25}.get(i, 0.0)
    if n > 8 and i >= n - 2:
        score += 0.4                      # closing sentences often hold the ask
    has_date = bool(DATEISH.search(sentence))
    if has_date:
        score += 1.0
    if has_date and EVENT.search(sentence):
        score += 1.0                      # "will be launched on January 22" type sentences
    if NUMBER.search(sentence):
        score += 0.3
    if ACTION.search(sentence):
        score += 1.0
    if sentence.endswith("?"):
        score += 0.5
    if subject_words and words:
        score += 2.0 * len(subject_words & words) / len(subject_words)
    if len(tokens) < 4:
        score -= 1.5
    elif len(tokens) > 50:
        score -= 1.0
    if len(tokens) >= 3 and sum(1 for t in tokens if HAS_DIGIT.search(t)) / len(tokens) > 0.5:
        score -= 1.0                      # table rows and number lists
    if DANGLING.match(sentence):
        score -= 0.75                     # prefer self-contained sentences
    return score

def _select(sents, subject_words, max_sentences, max_chars):
    n = len(sents)
    scores = [_score(i, n, s, subject_words) for i, s in enumerate(sents)]
    picked, total = [], 0

    def try_add(i):
        nonlocal total
        pair = [i - 1, i] if i > 0 and DANGLING.match(sents[i]) else [i]
        unit = [j for j in pair if j not in picked]
        if not unit:
            return
        cost = sum(len(sents[j]) for j in unit)
        if len(picked) + len(unit) > max_sentences:
            return                        # context counts toward the sentence budget
        if picked and total + cost > max_chars:
            return                        # and toward the character budget
        picked.extend(unit)
        total += cost

    try_add(max(range(n), key=lambda i: scores[i]))          # overall best sentence first
    if n >= 9:   # long email: best sentence from each third, so the whole email is covered
        for zone in (range(0, n // 3), range(n // 3, 2 * n // 3), range(2 * n // 3, n)):
            try_add(max(zone, key=lambda i: scores[i]))
    for i in sorted(range(n), key=lambda i: -scores[i]):
        try_add(i)
    return sorted(picked)

def summarize_with_info(subject, body, max_sentences=3, max_chars=600):
    raw = _clean_qp(body or "")
    text = _strip_junk(_clean_body(raw) or raw)
    text = URL.sub("[link removed]", text)
    heavy = _is_data_heavy(text)
    prefix = TABLE_PREFIX if heavy else ""
    sents = _sentences(text)
    if not sents:
        return ExtractiveSummary("(no readable text)", False)
    if len(text) > 1500:
        max_sentences, max_chars = max(max_sentences, 4), max(max_chars, 800)
    if len(sents) <= max_sentences and sum(len(s) for s in sents) <= max_chars:
        return ExtractiveSummary(prefix + sanitize_summary(" ".join(sents), max_chars=max_chars), True, heavy)
    subj = _words(re.sub(r"^\s*(?:(?:re|fw|fwd)\s*:\s*)+", "", subject or "", flags=re.I))
    chosen = [sents[i] for i in _select(sents, subj, max_sentences, max_chars)]
    return ExtractiveSummary(prefix + sanitize_summary(" ".join(chosen), max_chars=max_chars), False, heavy)

def summarize_extractive(subject, body, max_sentences=3, max_chars=600):
    return summarize_with_info(subject, body, max_sentences, max_chars).text