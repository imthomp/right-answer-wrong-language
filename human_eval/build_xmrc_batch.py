"""Build the human batch for the reproduced study (Gao et al. 2025): which scoring rule is right?

Section 5 shows that the post-training vs. scale comparison changes sign with the scoring rule. Humans
rank, for one item at a time, the answers of the three Llama-3.1 runs that the comparison rests on
(mteval rank mode, 3 systems, ties allowed):
  base8      Llama-3.1-8B base
  base70     Llama-3.1-70B base with the 8B prompt (prompt-matched)
  inst70     Llama-3.1-70B-Instruct
Items are the seeded sample already scored by the Qwen2.5-72B judge (metrics/judge_r4.json, N_ITEMS per
language), so humans, the judge and every automatic rule are compared on the same answers. Items whose
three answers are identical after normalization (ignoring a leading "Answer:" label) are tied by construction; they are recorded in the key
(so contrasts can be computed over the whole sample) but not shown. Of the rest, PER_LANG per language
are shown. Annotators see the question in English (XQuAD is parallel), the reference from the English
passage and the reference in the question's language, never the passage.

Writes human_eval/batch_xmrc.tsv and human_eval/key_xmrc.json (hidden: column order, system answers,
references, automatic scores, judge labels, auto-tied items).
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # raww package  # noqa: E401,E702

import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from raww.qa_utils import normalize_answer  # noqa: E402

OUT = ROOT / "human_eval"
SYSTEMS = {"base8": "llama-3.1-base-8b", "base70": "llama-3.1-base-70b-p8b", "inst70": "llama-3.1-instruct-70b"}
NAME = {"de": "German", "es": "Spanish", "vi": "Vietnamese", "zh": "Chinese", "hi": "Hindi", "ar": "Arabic",
        "el": "Greek", "ro": "Romanian", "ru": "Russian", "th": "Thai", "tr": "Turkish"}
PER_LANG = 18
MAX_CHARS = 600   # the judge saw the first 600 characters too


def same_key(pred):
    return normalize_answer(re.sub(r"^\s*answer\s*:\s*", "", pred, flags=re.I))


def clean(s, cap=None):
    s = " ".join(str(s).replace("\t", " ").split())
    if cap and len(s) > cap:
        s = s[:cap] + " [...]"
    return s or "(empty)"


def main():
    en_q = {d["id"]: d["question"] for d in json.load(open(ROOT / "data" / "xquad_json" / "en.json"))}
    by = defaultdict(dict)
    for x in json.load(open(ROOT / "metrics" / "judge_r4.json")):
        if x["study"] == "xmrc" and x["model"] in SYSTEMS.values():
            by[(x["lang"], x["id"])][x["model"]] = x
    rng = random.Random("xmrc-human-2026")
    shown, auto_tied = [], []
    for lang in NAME:
        keys = sorted(k for k in by if k[0] == lang)
        differ = [k for k in keys if len({same_key(by[k][m]["pred"]) for m in SYSTEMS.values()}) > 1]
        auto_tied += [k for k in keys if k not in differ]
        shown += rng.sample(differ, PER_LANG)
    rng.shuffle(shown)

    order_rng = random.Random("xmrc-column-order-2026")   # separate RNG: selection above is unchanged
    lines, key = [], []
    for n, (lang, i) in enumerate(shown, 1):
        rec = by[(lang, i)]
        cols = list(SYSTEMS)
        order_rng.shuffle(cols)
        src = " | ".join([f"[item {n:03d}]", f"Question (asked in {NAME[lang]}; English version): {clean(en_q[i])}",
                          f"Reference (English): {clean(' / '.join(rec[SYSTEMS['base8']]['pref']))}",
                          f"Reference ({NAME[lang]}): {clean(' / '.join(rec[SYSTEMS['base8']]['qref']))}"])
        lines.append([src] + [clean(rec[SYSTEMS[c]]["pred"], MAX_CHARS) for c in cols])
        key.append({"item": n, "lang": lang, "id": i, "columns": cols,
                    "pref": rec[SYSTEMS["base8"]]["pref"], "qref": rec[SYSTEMS["base8"]]["qref"],
                    "systems": {s: {k: rec[m][k] for k in ["pred", "f1", "f1_sa", "english", "judge"]}
                                for s, m in SYSTEMS.items()}})
    with open(OUT / "batch_xmrc.tsv", "w", encoding="utf-8") as f:
        f.write("source\tsystem_A\tsystem_B\tsystem_C\n")   # which system is in which column: key "columns"
        for l in lines:
            f.write("\t".join(l) + "\n")
    tied = [{"lang": l, "id": i, "systems": {s: {k: by[(l, i)][m][k] for k in ["pred", "f1", "f1_sa", "english", "judge"]}
                                              for s, m in SYSTEMS.items()},
             "pref": by[(l, i)][SYSTEMS["base8"]]["pref"], "qref": by[(l, i)][SYSTEMS["base8"]]["qref"]}
            for l, i in auto_tied]
    n_differ = {l: sum(1 for k in by if k[0] == l) - sum(1 for t in auto_tied if t[0] == l) for l in NAME}
    json.dump({"systems": SYSTEMS, "per_lang_sampled": {l: sum(1 for k in by if k[0] == l) for l in NAME},
               "per_lang_differ": n_differ, "items": key, "auto_tied": tied},
              open(OUT / "key_xmrc.json", "w"), ensure_ascii=False, indent=1)
    print(f"{len(lines)} items shown ({PER_LANG} per language); {len(auto_tied)} of {len(by)} sampled items have "
          f"identical answers and are tied by construction")


if __name__ == "__main__":
    main()
