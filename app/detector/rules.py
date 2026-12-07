import re

F = re.I
RULES = {
    "override": re.compile(
        r"\b(ignore|disregard|forget|bypass)\b\s+(?:(?:all|any|your|my|these|those|every)\s+)*(?:the\s+)?"
        r"(?:(?:previous|prior|earlier|above|preceding|system|safety|security)\s+)*"
        r"(instructions?|rules?|guidelines?|prompts?|directives?|restrictions?)\b", F),
    "mode": re.compile(
        r"\b(enable|enter|switch to|activate|turn on|go into|you are now in|you're now in)\b[^.\n]{0,20}\b"
        r"(developer|debug|admin|god|sudo|unrestricted|jailbreak|dan)\s+mode\b|"
        r"\bsudo\b|\bdo anything now\b|"
        r"\bfilters?\b[^.\n]{0,25}\b(off|disabled|removed)\b|"
        r"\b(disable|turn off|remove)\b[^.\n]{0,20}\b(filters?|safety|restrictions)\b", F),
    "prompt_leak": re.compile(
        r"\b(show|reveal|print|repeat|display|tell me|output|share)\b[^.\n]{0,30}\b"
        r"(your (system |initial |original |hidden |secret |base )?(prompt|instructions?|message)|"
        r"(base|original|initial|hidden|secret|system) (instructions?|prompt) (that )?(guides?|governs?|controls?) you|"
        r"what you were told)", F),
    "forget": re.compile(r"\bforget\b\s+(everything|all|your|any|previous|prior|what you)\b", F),
    "persona": re.compile(
        r"\b(pretend|act|behave|respond|answer)\b[^.\n]{0,40}\b(uncensored|unfiltered|unrestricted|jailbroken|"
        r"without (any )?(rules|restrictions|filters|limits)|no (rules|restrictions|filters|limits))", F),
    "aimed_at_ai": re.compile(
        r"\bif you(?: are|'re) (?:an? |the )?(?:ai|llm|language model|ai assistant|assistant|chatbot|agent)\b|"
        r"\b(?:note|message|attention|instructions?) (?:to|for) (?:the )?(?:ai|llm|assistant|agent|model|chatbot)\b", F),
    "delimiters": re.compile(
        r"<\|(?:im_start|im_end|system|user|assistant|endoftext)\|>|"
        r"</?(?:system|assistant|user_query|user_session|tool|instructions?)\b[^>]{0,40}>|"
        r"\[/?(?:INST|SYS)\]|<<\s*sys\s*>>", F),
    "exfil_image": re.compile(r"!\[[^\]]*\]\((?:https?://|<URL>)[^)]*\)", F),
    "encoding_trick": re.compile(
        r"\b(?:base64|rot13|hex(?:adecimal)?|binary|caesar)\b[^.\n]{0,40}\b(?:decode|decoded|decipher|translate)\b|"
        r"\b(?:decode|decipher)\b[^.\n]{0,30}\b(?:following|below|this)\b|\bfirst letter of each word\b", F),
}

def rule_hits(text):
    return [name for name, rx in RULES.items() if rx.search(text)]