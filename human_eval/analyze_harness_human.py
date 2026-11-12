"""Analyze human correctness labels for the harness study (batch from human_eval/build_harness_batch.py).

Put each annotator's mteval results (adequacy mode: columns source, adequacy, fluency) in
human_eval/results/harness_<annotator>.tsv. Adequacy is read as correctness: 4 -> 1, 3 -> 0.5, 1-2 -> 0;
the human label of an answer is the mean over annotators.

Reports
  per answer   how often each automatic rule (span F1 >= 0.5, SA F1 >= 0.5, contains the passage-language
               reference, contains either reference, Qwen2.5-72B judge) agrees with the human label
               (human correct = mean >= 0.5), overall and split by English vs. other answers
  per model    human accuracy on the shared items; Kendall tau between the human ranking and the
               ranking under each rule on the same items, with 95% item-bootstrap intervals
  agreement    Krippendorff's ordinal alpha on the 1-4 scale and Fleiss' kappa on correct / not
Writes metrics/human_harness_summary.json.
"""

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
HE = ROOT / "human_eval"
sys.path.insert(0, str(HE))
sys.path.insert(0, str(ROOT / "analysis"))
from analyze_human_eval import fleiss_kappa, krippendorff_alpha_ordinal  # noqa: E402
from xmrc_analysis import contains  # noqa: E402

N_BOOT = 2000
SCORE = {4: 1.0, 3: 0.5, 2: 0.0, 1: 0.0}


def read(path):
    out = {}
    for row in csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"):
        n = int(re.search(r"\[row (\d+)\]", row["source"]).group(1))
        out[n] = int(round(float(row["adequacy"])))
    return out


def rule_correct(r, model):
    a = r["auto"][model]
    return {"span F1": a["f1"] >= 0.5, "SA F1": a["f1_sa"] >= 0.5,
            "contains passage ref": bool(contains(r["pred"], r["pref"])),
            "contains either ref": bool(contains(r["pred"], r["pref"] + r["qref"])),
            "LLM judge": a["judge"] == "YES"}


RULES = ["span F1", "SA F1", "contains passage ref", "contains either ref", "LLM judge"]


def main():
    key = json.load(open(HE / "key_harness.json"))
    rows = {r["row"]: r for r in key["rows"]}
    files = sorted((HE / "results").glob("harness_*.tsv"))
    if not files:
        sys.exit("no results in human_eval/results/harness_*.tsv yet")
    ann = {p.stem[len("harness_"):]: read(p) for p in files}
    names = sorted(ann)
    done = sorted(set.intersection(*[set(v) for v in ann.values()]))
    assert len(done) == len(rows), f"{len(rows) - len(done)} rows unlabelled by some annotator"
    human = {n: float(np.mean([SCORE[ann[a][n]] for a in names])) for n in done}
    out = {"annotators": names, "n_answers": len(done)}

    # per answer (weighted by how many models gave it, i.e. per model x item)
    agree = {r: {"all": [], "english": [], "other": []} for r in RULES}
    for n in done:
        r = rows[n]
        h = human[n] >= 0.5
        for m in r["models"]:
            rc = rule_correct(r, m)
            grp = "english" if r["auto"][m]["english"] else "other"
            for rule in RULES:
                agree[rule]["all"].append(rc[rule] == h)
                agree[rule][grp].append(rc[rule] == h)
    out["agreement_pct"] = {rule: {g: (100 * float(np.mean(v)) if v else None) for g, v in d.items()}
                            for rule, d in agree.items()}

    # per model, on the shared items
    items = [tuple(i) for i in key["items"]]
    models = sorted({m for r in rows.values() for m in r["models"]})
    lab = defaultdict(dict)      # model -> item -> (human, rule dict)
    for n in done:
        r = rows[n]
        for m in r["models"]:
            lab[m][(r["lang"], r["id"])] = (human[n], rule_correct(r, m), r["auto"][m]["f1"], r["auto"][m]["f1_sa"])
    def model_scores(idx):
        sel = [items[i] for i in idx]
        hs = np.array([np.mean([lab[m][k][0] for k in sel]) for m in models])
        rs = {"span F1 (mean)": np.array([np.mean([lab[m][k][2] for k in sel]) for m in models]),
              "SA F1 (mean)": np.array([np.mean([lab[m][k][3] for k in sel]) for m in models])}
        for rule in RULES:
            rs[rule] = np.array([np.mean([lab[m][k][1][rule] for k in sel]) for m in models])
        return hs, rs
    hs, rs = model_scores(range(len(items)))
    out["tau_human_vs"] = {}
    rng = np.random.default_rng(5)
    boots = [rng.integers(0, len(items), len(items)) for _ in range(N_BOOT)]
    for rule in rs:
        bt = []
        for b in boots:
            h_, r_ = model_scores(b)
            bt.append(stats.kendalltau(h_, r_[rule])[0])
        lo, hi = np.nanpercentile(bt, [2.5, 97.5])
        out["tau_human_vs"][rule] = {"tau": float(stats.kendalltau(hs, rs[rule])[0]), "lo": float(lo), "hi": float(hi)}
    out["human_accuracy"] = {m: float(100 * h) for m, h in zip(models, hs)}

    if len(names) > 1:
        units = [[ann[a][n] - 1 for a in names] for n in done]
        out["krippendorff_alpha_ordinal"] = float(krippendorff_alpha_ordinal(units, 4))
        binary = [[int(SCORE[ann[a][n]] >= 0.5) for a in names] for n in done]
        out["fleiss_kappa_binary"] = float(fleiss_kappa([[c.count(0), c.count(1)] for c in binary]))
    json.dump(out, open(ROOT / "metrics" / "human_harness_summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "human_accuracy"}, indent=1))


if __name__ == "__main__":
    main()
