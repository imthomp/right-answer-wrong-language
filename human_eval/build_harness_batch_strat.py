"""Stratified human batch for the harness study (replaces build_harness_batch.py's proportional batch).

The proportional batch spent most labels on answers every score already agrees on. Here, distinct answers
(after normalization, ignoring a leading "Answer:") to N_ITEMS seeded items of the judged harness sample
(metrics/judge_r4.json) are grouped by which automatic scores accept them:
  span = span F1 >= 0.5, sa = SA F1 >= 0.5, cont = contains the passage-language or question-language reference
Every answer whose scores DISAGREE is labelled; of the answers all three scores accept or all reject,
AGREE_PER_STRATUM are sampled per stratum (with their sampling rate kept in the key, so estimates can be
reweighted to all answers). PILOT_ITEMS further items, disjoint from the main batch, give the pilot.

mteval adequacy mode (one answer per row; 4 correct, 3 partly correct, 2 wrong, 1 not an answer).
Writes human_eval/batch_harness_strat.tsv, human_eval/key_harness_strat.json,
human_eval/pilot/pilot_harness.tsv and human_eval/pilot/key_pilot_harness.json.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # raww package  # noqa: E401,E702

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
from raww.qa_utils import normalize_answer  # noqa: E402
from xmrc_analysis import contains  # noqa: E402

OUT = ROOT / "human_eval"
NAME = {"ar": "Arabic", "zh": "Chinese", "hi": "Hindi"}
N_ITEMS_PER_LANG = 40
AGREE_PER_STRATUM = 75
PILOT_ROWS = 30
MAX_CHARS = 600


def same_key(pred):
    return normalize_answer(re.sub(r"^\s*answer\s*:\s*", "", pred, flags=re.I))


def clean(s, cap=None):
    s = " ".join(str(s).replace("\t", " ").split())
    if cap and len(s) > cap:
        s = s[:cap] + " [...]"
    return s or "(empty)"


def stratum(x):
    span, sa = x["f1"] >= 0.5, x["f1_sa"] >= 0.5
    cont = bool(contains(x["pred"], x["pref"] + x["qref"]))
    if span and sa and cont:
        return "agree_correct"
    if not (span or sa or cont):
        return "agree_wrong"
    return f"span{'+' if span else '-'}_sa{'+' if sa else '-'}_cont{'+' if cont else '-'}"


def answers_for(items, by):
    rows = []
    for lang, i in items:
        groups = defaultdict(list)
        for x in by[(lang, i)]:
            groups[same_key(x["pred"])].append(x)
        for xs in groups.values():
            x = xs[0]
            rows.append({"lang": lang, "id": i, "question": x["question"], "pref": x["pref"], "qref": x["qref"],
                         "pred": x["pred"], "stratum": stratum(x), "models": sorted(y["model"] for y in xs),
                         "auto": {y["model"]: {"f1": y["f1"], "f1_sa": y["f1_sa"], "english": y["english"],
                                               "judge": y["judge"]} for y in xs}})
    return rows


def write_batch(rows, tsv, key_path, extra):
    with open(tsv, "w", encoding="utf-8") as f:
        f.write("source\tanswer\n")
        for n, r in enumerate(rows, 1):
            r["row"] = n
            src = " | ".join([f"[row {n:04d}]", f"Question: {clean(r['question'])}",
                              f"Reference ({NAME[r['lang']]}): {clean(' / '.join(r['pref']))}",
                              f"Reference (English): {clean(' / '.join(r['qref']))}"])
            f.write(f"{src}\t{clean(r['pred'], MAX_CHARS)}\n")
    json.dump({**extra, "rows": rows}, open(key_path, "w"), ensure_ascii=False, indent=1)


def main():
    by = defaultdict(list)
    for x in json.load(open(ROOT / "metrics" / "judge_r4.json")):
        if x["study"] == "harness":
            by[(x["lang"], x["id"])].append(x)
    rng = random.Random("harness-human-strat-2026")
    main_items, rest = [], []
    for lang in NAME:
        ks = sorted(k for k in by if k[0] == lang)
        rng.shuffle(ks)
        main_items += ks[:N_ITEMS_PER_LANG]
        rest += ks[N_ITEMS_PER_LANG:]
    allrows = answers_for(main_items, by)
    pop = Counter(r["stratum"] for r in allrows)
    keep, rates = [], {}
    for s, n in pop.items():
        rs = [r for r in allrows if r["stratum"] == s]
        if s.startswith("agree"):
            take = rng.sample(rs, min(AGREE_PER_STRATUM, n))
            rates[s] = len(take) / n
        else:
            take, rates[s] = rs, 1.0
        keep += take
    rng.shuffle(keep)
    write_batch(keep, OUT / "batch_harness_strat.tsv", OUT / "key_harness_strat.json",
                {"items": [list(k) for k in main_items], "stratum_population": dict(pop), "sampling_rate": rates})
    # pilot: other items, a stratified mix (disagreements oversampled like the main batch)
    prow = answers_for(rest, by)
    dis = [r for r in prow if not r["stratum"].startswith("agree")]
    agr = [r for r in prow if r["stratum"].startswith("agree")]
    pilot = rng.sample(dis, PILOT_ROWS * 2 // 3) + rng.sample(agr, PILOT_ROWS - PILOT_ROWS * 2 // 3)
    rng.shuffle(pilot)
    (OUT / "pilot").mkdir(exist_ok=True)
    write_batch(pilot, OUT / "pilot" / "pilot_harness.tsv", OUT / "pilot" / "key_pilot_harness.json",
                {"note": "pilot only; items disjoint from batch_harness_strat"})
    print(f"main: {len(keep)} answers from {len(main_items)} items; strata labelled / population:")
    for s in sorted(pop):
        print(f"  {s:24s} {sum(r['stratum'] == s for r in keep):4d} / {pop[s]:4d}")
    print(f"pilot: {len(pilot)} answers from items outside the main batch")


if __name__ == "__main__":
    main()
