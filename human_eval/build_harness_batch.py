"""Build the human batch for the harness study: which score tracks correctness, and which ranking is right?

Items are the seeded lm-evaluation-harness MLQA sample already scored by the Qwen2.5-72B judge
(metrics/judge_r4.json, study "harness": English question over an ar/zh/hi passage, 33 models).
PER_LANG items per language are drawn; every distinct answer to them (after normalization, ignoring a
leading "Answer:" label) is labelled once, so each model gets a human score on the same items.

mteval adequacy mode (one answer per row, 1-4 slider), used as a correctness scale:
  4 correct (either language, any length)   3 partly correct   2 wrong   1 empty or not an answer
Annotators see the English question, the reference in the passage's language and its English parallel,
never the passage. Rows are shuffled.

Writes human_eval/batch_harness.tsv and human_eval/key_harness.json (hidden: item, answer, which models
gave it, automatic scores, judge labels).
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
NAME = {"ar": "Arabic", "zh": "Chinese", "hi": "Hindi"}
PER_LANG = 15
MAX_CHARS = 600


def same_key(pred):
    return normalize_answer(re.sub(r"^\s*answer\s*:\s*", "", pred, flags=re.I))


def clean(s, cap=None):
    s = " ".join(str(s).replace("\t", " ").split())
    if cap and len(s) > cap:
        s = s[:cap] + " [...]"
    return s or "(empty)"


def main():
    by = defaultdict(list)
    for x in json.load(open(ROOT / "metrics" / "judge_r4.json")):
        if x["study"] == "harness":
            by[(x["lang"], x["id"])].append(x)
    rng = random.Random("harness-human-2026")
    chosen = []
    for lang in NAME:
        chosen += rng.sample(sorted(k for k in by if k[0] == lang), PER_LANG)
    rows = []
    for lang, i in chosen:
        groups = defaultdict(list)
        for x in by[(lang, i)]:
            groups[same_key(x["pred"])].append(x)
        for k, xs in groups.items():
            rows.append({"lang": lang, "id": i, "question": xs[0]["question"], "pref": xs[0]["pref"],
                         "qref": xs[0]["qref"], "pred": xs[0]["pred"], "models": sorted(x["model"] for x in xs),
                         "auto": {x["model"]: {"f1": x["f1"], "f1_sa": x["f1_sa"], "english": x["english"],
                                               "judge": x["judge"]} for x in xs}})
    rng.shuffle(rows)
    with open(OUT / "batch_harness.tsv", "w", encoding="utf-8") as f:
        f.write("source\tanswer\n")
        for n, r in enumerate(rows, 1):
            r["row"] = n
            src = " | ".join([f"[row {n:04d}]", f"Question: {clean(r['question'])}",
                              f"Reference ({NAME[r['lang']]}): {clean(' / '.join(r['pref']))}",
                              f"Reference (English): {clean(' / '.join(r['qref']))}"])
            f.write(f"{src}\t{clean(r['pred'], MAX_CHARS)}\n")
    json.dump({"per_lang": PER_LANG, "items": [list(k) for k in chosen], "rows": rows},
              open(OUT / "key_harness.json", "w"), ensure_ascii=False, indent=1)
    print(f"{len(rows)} answers to label for {len(chosen)} items ({PER_LANG} per language)")


if __name__ == "__main__":
    main()
