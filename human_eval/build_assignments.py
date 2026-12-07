"""Per-annotator sheets for the main human evaluation: 5 annotators now (A1-A5), 3 reserve (A6-A8).

Budget per annotator: HARNESS_PER harness answers (including the SHARED calibration answers, which every
annotator labels, mixed in at random positions), about 40 minutes at the pilot pace. Items come from the
stratified batch (key_harness_strat.json); groups are defined by the automatic scores, never by human labels.
(The ranking task on the reproduced study was dropped on 2026-12-07, before any labelling.)

Harness. A1-A5: all answers in the two SA-disputed groups (span F1 rejects, SA F1 accepts; the core
cross-lingual case) plus seeded samples of the other groups, each answer labelled by two annotators, spread
evenly over the 10 annotator pairs. A6-A8 (reserve): further answers of the non-core groups, each labelled
by two reserve annotators. Shared: SHARED answers labelled by all deployed annotators.
Writes human_eval/annotators/A<k>/harness_A<k>.csv (glossed, shuffled per annotator)
and human_eval/annotators/assignment_key.json (sheet row -> batch row; which rows are shared).
"""
import copy
import itertools
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HE = ROOT / "human_eval"
sys.path.insert(0, str(HE))
from build_sheets import harness_sheet  # noqa: E402

HARNESS_PER, SHARED = 160, 20
NOW, RESERVE = ["A1", "A2", "A3", "A4", "A5"], ["A6", "A7", "A8"]
CORE = ["span-_sa+_cont+", "span-_sa+_cont-"]
ROUND1_OTHER = {"span-_sa-_cont+": 100, "span+_sa+_cont-": 45}      # remainder of round 1 goes to agreed answers
ROUND2_OTHER = {"span-_sa-_cont+": 110, "span+_sa+_cont-": 63}


def pair_split(items, people, rng):
    """Give each item to two annotators, spreading items evenly over all pairs."""
    pairs = list(itertools.combinations(people, 2))
    items = items[:]
    rng.shuffle(items)
    out = {p: [] for p in people}
    for k, it in enumerate(items):
        a, b = pairs[k % len(pairs)]
        out[a].append(it); out[b].append(it)
    return out


def main():
    rng = random.Random("assignments-2026")
    key = json.load(open(HE / "key_harness_strat.json"))
    rows = key["rows"]
    by = {}
    for r in rows:
        by.setdefault(r["stratum"], []).append(r["row"])
    for v in by.values():
        rng.shuffle(v)
    take = lambda s, n: [by[s].pop() for _ in range(min(n, len(by[s])))]
    core = [i for s in CORE for i in take(s, len(by[s]))]
    r1 = core + [i for s, n in ROUND1_OTHER.items() for i in take(s, n)]
    per_pair_total = len(NOW) * (HARNESS_PER - SHARED) // 2
    agree = ["agree_correct", "agree_wrong"]
    while len(r1) < per_pair_total:
        s = agree[len(r1) % 2]
        if by[s]:
            r1.append(by[s].pop())
    shared = [by[s].pop() for s in ["span-_sa-_cont+", "span+_sa+_cont-", "agree_correct", "agree_wrong"] for _ in range(5)][:SHARED]
    r2 = [i for s, n in ROUND2_OTHER.items() for i in take(s, n)]
    while len(r2) < len(RESERVE) * (HARNESS_PER - SHARED) // 2:
        s = agree[len(r2) % 2]
        if by[s]:
            r2.append(by[s].pop())
        elif not any(by[t] for t in agree):
            break
    h = pair_split(r1, NOW, rng)
    h.update(pair_split(r2, RESERVE, rng))
    # write
    gl = json.load(open(HE / "glosses.json"))
    rowmap = {r["row"]: r for r in rows}
    out_key = {"harness": {}, "shared_harness": shared, "now": NOW, "reserve": RESERVE}
    base = HE / "annotators"
    for p in NOW + RESERVE:
        mine = h[p] + shared
        rng.shuffle(mine)
        sheet_rows = []
        for n, i in enumerate(mine, 1):
            r = copy.deepcopy(rowmap[i]); r["row"] = n; sheet_rows.append(r)
        (base / p).mkdir(parents=True, exist_ok=True)
        harness_sheet(sheet_rows, base / p / f"harness_{p}.csv", gl)
        out_key["harness"][p] = mine          # sheet row n -> batch row mine[n-1]
    json.dump(out_key, open(base / "assignment_key.json", "w"), indent=1)
    print(f"harness: round 1 {len(r1)} answers x2 + {len(shared)} shared x{len(NOW)} "
          f"({len(core)} core); reserve {len(r2)} answers x2")
    print("per annotator harness:", {p: len(h[p]) + len(shared) for p in NOW + RESERVE})


if __name__ == "__main__":
    main()
