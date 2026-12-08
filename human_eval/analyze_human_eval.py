"""Analyze pairwise (rank-mode) mteval results for the human study.

Put each annotator's results (TSV from mteval's results link: columns source, system_A, system_B,
values = rank 1/2, equal = tie) in human_eval/results/<annotator>.tsv (main batch) or
human_eval/results/speaker_<lang>_<annotator>.tsv (speaker batches; analysed separately).
Which system is in column A varies per item (key.json "column_A"); read_results undoes the swap.

Reports, as in the lab's rank evaluations: rank metric per system, wins and ties, Fleiss' kappa over
{en-SFT, tie, transfer}, Krippendorff's alpha (ordinal, 0 = en-SFT, 1 = tie, 2 = transfer),
unanimous / soft / hard-with-tie / hard disagreements, paired approximate-randomization p for the
rank difference, and how often standard and script-aware F1 agree with the human majority.
Writes metrics/human_eval_summary.json.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # raww package  # noqa: E401,E702

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
HE = ROOT / "human_eval"
CATS = ["en_sft", "tie", "transfer"]


def read_results(path, key):
    """Ranks per item as (en-SFT rank, transfer rank), undoing the per-item column swap."""
    out = {}
    for row in csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"):
        item = int(re.search(r"\[item (\d+)\]", row["source"]).group(1))
        a, b = int(row["system_A"]), int(row["system_B"])
        out[item] = (a, b) if key[item]["column_A"] == "en_sft" else (b, a)
    return out


def pref(ranks):
    a, b = ranks
    return "tie" if a == b else ("en_sft" if a < b else "transfer")


def fleiss_kappa(table):
    table = np.asarray(table, float)
    n = table.sum(1)[0]
    p_j = table.sum(0) / table.sum()
    p_i = ((table ** 2).sum(1) - n) / (n * (n - 1))
    return (p_i.mean() - (p_j ** 2).sum()) / (1 - (p_j ** 2).sum())


def krippendorff_alpha_ordinal(units, k):
    """units: list of lists of category indices 0..k-1 (None = missing)."""
    o = np.zeros((k, k))
    for r in units:
        r = [x for x in r if x is not None]
        m = len(r)
        if m < 2:
            continue
        for a in range(m):
            for b in range(m):
                if a != b:
                    o[r[a], r[b]] += 1 / (m - 1)
    n_c = o.sum(1)
    n = n_c.sum()
    delta = np.array([[(n_c[min(c, d):max(c, d) + 1].sum() - (n_c[c] + n_c[d]) / 2) ** 2
                       for d in range(k)] for c in range(k)])
    e = np.outer(n_c, n_c) - np.diag(n_c)
    return 1 - ((o * delta).sum() / n) / ((e * delta).sum() / (n * (n - 1)))


def approx_randomization(diffs, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    diffs = np.asarray(diffs, float)
    obs = abs(diffs.mean())
    signs = rng.choice([-1, 1], size=(n, len(diffs)))
    return (1 + (np.abs((signs * diffs).mean(1)) >= obs).sum()) / (n + 1)


def char_f1(pred, gold):
    """Character-level F1 (same definition as analysis/generate_macros_v2.py)."""
    from raww.qa_utils import normalize_answer
    p = [c for c in normalize_answer(pred) if not c.isspace()]
    g = [c for c in normalize_answer(gold) if not c.isspace()]
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 200 * pr * rc / (pr + rc)


def metric_pref(item, metric):
    from raww.qa_utils import f1_score

    def score(pred):
        std = max(f1_score(pred, g) for g in item["gold"])
        if metric == "standard F1":
            return std
        nat = max(char_f1(pred, g) for g in item["gold"]) if item["lang"] in ("zh", "th") else std
        return max(nat, max(f1_score(pred, g) for g in item["en_gold"]))

    a, b = score(item["en_sft_pred"]), score(item["transfer_pred"])
    return "tie" if abs(a - b) < 1e-9 else ("en_sft" if a > b else "transfer")


def summarize(files, key):
    ann = {p.stem: read_results(p, key) for p in files}
    names = sorted(ann)
    items = sorted(set.intersection(*[set(v) for v in ann.values()]))
    per_ann = {}
    for a in names:
        prefs = Counter(pref(ann[a][i]) for i in items)
        per_ann[a] = {"rank_en_sft": round(float(np.mean([ann[a][i][0] for i in items])), 3),
                      "rank_transfer": round(float(np.mean([ann[a][i][1] for i in items])), 3),
                      "wins_en_sft": prefs["en_sft"], "wins_transfer": prefs["transfer"],
                      "ties": prefs["tie"]}
    out = {"annotators": names, "n_items": len(items), "per_annotator": per_ann,
           "rank_en_sft": round(float(np.mean([v["rank_en_sft"] for v in per_ann.values()])), 3),
           "rank_transfer": round(float(np.mean([v["rank_transfer"] for v in per_ann.values()])), 3),
           "wins_en_sft": float(np.mean([v["wins_en_sft"] for v in per_ann.values()])),
           "wins_transfer": float(np.mean([v["wins_transfer"] for v in per_ann.values()])),
           "ties": float(np.mean([v["ties"] for v in per_ann.values()]))}
    diffs = [np.mean([ann[a][i][1] - ann[a][i][0] for a in names]) for i in items]
    out["rank_diff_ar_p"] = round(float(approx_randomization(diffs)), 4)
    if len(names) > 1:
        cats = [[pref(ann[a][i]) for a in names] for i in items]
        out["fleiss_kappa"] = round(float(fleiss_kappa([[c.count(x) for x in CATS] for c in cats])), 3)
        out["krippendorff_alpha_ordinal"] = round(float(krippendorff_alpha_ordinal(
            [[CATS.index(x) for x in c] for c in cats], 3)), 3)
        u = soft = hard_tie = hard = 0
        for c in cats:
            s = set(c)
            if len(s) == 1:
                u += 1
            elif {"en_sft", "transfer"} <= s:
                hard_tie, hard = (hard_tie + 1, hard) if "tie" in s else (hard_tie, hard + 1)
            else:
                soft += 1
        out.update(unanimous=u, soft=soft, hard_with_tie=hard_tie, hard=hard)
    majority = {}
    for i in items:
        top = Counter(pref(ann[a][i]) for a in names).most_common()
        if len(top) == 1 or top[0][1] > top[1][1]:
            majority[i] = top[0][0]
    out["majority_counts"] = dict(Counter(majority.values()))
    out["n_no_majority"] = len(items) - len(majority)
    for metric in ["standard F1", "script-aware F1"]:
        mp = {i: metric_pref(key[i], metric) for i in items}
        out[f"{metric} prefers"] = dict(Counter(mp.values()))
        out[f"{metric} agrees with majority (%)"] = round(
            100 * float(np.mean([mp[i] == majority[i] for i in majority])), 1) if majority else None
    return out


def main():
    key = {k["item"]: k for k in json.load(open(HE / "key.json"))}
    res = sorted((HE / "results").glob("*.tsv"))
    main_files = [p for p in res if not p.name.startswith("speaker_")]
    if not main_files:
        sys.exit("no results in human_eval/results/ yet")
    summary = {"main": summarize(main_files, key)}
    for lang in ["ar", "zh", "hi", "th"]:
        sp = [p for p in res if p.name.startswith(f"speaker_{lang}_")]
        if sp:
            summary[f"speaker_{lang}"] = summarize(sp, key)
    json.dump(summary, open(ROOT / "metrics" / "human_eval_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
