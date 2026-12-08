"""Is script-aware F1 neutral between English and native-script answers? (persona-review check)

Against the LLM judge (metrics/judge_sample.json), split non-Latin items by output language and report
how often each metric misses judge-accepted answers and accepts judge-rejected ones. Uses the same
metric definitions as analysis/generate_macros_v2.py (copied, so this runs without the full generator).
Exploratory: prints only, writes nothing to the macro SSOT.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # raww package  # noqa: E401,E702

import json
import re
import string
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from raww.qa_utils import f1_score  # noqa: E402

ARTICLES = {"en": r"\b(a|an|the)\b", "es": r"\b(un|una|unos|unas|el|la|los|las)\b",
            "vi": r"\b(của|là|cái|chiếc|những)\b",
            "de": r"\b(ein|eine|einen|einem|eines|einer|der|die|das|den|dem|des)\b",
            "ar": r"\sال^|ال"}
PUNCT = set(string.punctuation)
SEG_RANGE = {"zh": r"[一-龥]"}   # Thai: newmm words (characters are letters, not morphemes)
from pythainlp.tokenize import word_tokenize as _thai_words  # noqa: E402
THRESH = 50 - 1e-6
NONLATIN = ("ar", "zh", "hi", "th")


def norm_official(text, lang):
    text = "".join(ch for ch in text.lower() if ch not in PUNCT and not unicodedata.category(ch).startswith("P"))
    if lang in ARTICLES:
        text = re.sub(ARTICLES[lang], " ", text)
    return " ".join(text.split())


def segment(text, lang):
    if lang == "th":
        return [t for t in _thai_words(text, engine="newmm") if t.strip()]
    if lang not in SEG_RANGE:
        return text.split()
    out, buf = [], ""
    for ch in text:
        if re.match(SEG_RANGE[lang], ch):
            out += buf.split()
            buf = ""
            out.append(ch)
        else:
            buf += ch
    return out + buf.split()


def nat_f1(pred, gold, lang):
    p, g = segment(norm_official(pred, lang), lang), segment(norm_official(gold, lang), lang)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 200 * pr * rc / (pr + rc)


def is_english(pred):
    letters = [c for c in pred if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) / len(letters) > 0.8


def main():
    items = [it for it in json.load(open(ROOT / "metrics" / "judge_sample.json")) if it["lang"] in NONLATIN]
    rows = []
    for it in items:
        lang, pred = it["lang"], it["pred"]
        std = max(f1_score(pred, g) for g in it["gold"])
        nat = max(nat_f1(pred, g, lang) for g in it["gold"])
        sa = max(nat, max(f1_score(pred, g) for g in it["en_gold"]))
        rows.append({"eng": is_english(pred), "judge": it["judge"] == "YES",
                     "std": std >= THRESH, "sa": sa >= THRESH, "source": it["source"], "task": it["task"]})
    print(f"non-Latin judged items: {len(rows)}")
    for grp, sel in [("English answers", lambda r: r["eng"]), ("native-script answers", lambda r: not r["eng"])]:
        g = [r for r in rows if sel(r)]
        yes = [r for r in g if r["judge"]]
        no = [r for r in g if not r["judge"]]
        print(f"\n{grp}: n={len(g)}, judge-accepted {len(yes)} ({100 * len(yes) / len(g):.0f}%)")
        for m in ["std", "sa"]:
            miss = sum(not r[m] for r in yes) / max(1, len(yes))
            fa = sum(r[m] for r in no) / max(1, len(no))
            agree = np.mean([r[m] == r["judge"] for r in g])
            print(f"  {m:>3}: miss {100 * miss:5.1f}% of judge-yes   false-accept {100 * fa:5.1f}% of judge-no"
                  f"   agreement {100 * agree:5.1f}%")
    # per system, NIAH only: judge-accept rate vs SA-accept rate (does SA track the judge for each system?)
    print("\nNIAH, per system: judge-accept % vs SA-accept % (non-Latin)")
    for src in sorted({r["source"] for r in rows if r["task"] == "niah"}):
        g = [r for r in rows if r["source"] == src]
        print(f"  {src:45s} n={len(g):3d} English {100 * np.mean([r['eng'] for r in g]):3.0f}%"
              f"  judge {100 * np.mean([r['judge'] for r in g]):5.1f}  SA {100 * np.mean([r['sa'] for r in g]):5.1f}"
              f"  std {100 * np.mean([r['std'] for r in g]):5.1f}")


if __name__ == "__main__":
    main()
