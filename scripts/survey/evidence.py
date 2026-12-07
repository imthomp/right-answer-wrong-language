"""Systematic search, step 4 helper: print evidence snippets from each full text for manual coding."""
import re
import sys
from pathlib import Path

TXT = Path(__file__).resolve().parents[2] / "metrics" / "survey" / "fulltext"
PATS = {"setting": r"cross-lingual|XQuAD|MLQA|XOR|TyDi|G-XLT|question (is|in) English|English (question|passage|context)",
        "metric": r"\bF1\b|exact match|\bEM\b|containment|contains the|string match|accuracy",
        "answer_lang": r"answer(s|ed)? in English|answer language|language of the (answer|response|output)|respond in|"
                       r"output language|language (drift|fidelity|consistency|confusion)|code-switch|in the (query|question)'s language|"
                       r"target language|script"}


def snippets(text, pat, k, width=170):
    out = []
    for m in re.finditer(pat, text, re.I):
        s = text[max(0, m.start() - width // 2): m.end() + width // 2].replace("\n", " ")
        if not any(s[:60] in o for o in out):
            out.append(s)
        if len(out) >= k:
            break
    return out


for n in sys.argv[1:]:
    t = (TXT / f"{n}.txt").read_text()
    body = t.split("References")[0] if t.count("References") else t
    print(f"===== #{n} {t.splitlines()[1][6:100]}")
    for name, pat in PATS.items():
        for s in snippets(body, pat, 3):
            print(f"  [{name}] {s}")
