"""Analyze the human ranks for the reproduced study (batch from human_eval/build_xmrc_batch.py).

Put each annotator's mteval results (rank mode: columns source, system_A, system_B, system_C; values are
ranks, equal = tie) in human_eval/results/xmrc_<annotator>.tsv. Column order varies per item
(key_xmrc.json "columns"); read_results undoes it.

Two contrasts, as in Section 5 (each a pairwise preference per item: +1 the second system is better,
0 tie, -1 the first is better):
  post    base70 -> inst70   (post-training at 70B, prompt-matched)
  scale   base8  -> base70   (scale, base models, prompt-matched)
Reports per contrast:
  - net win rate (%, wins minus losses of the second system) under the human majority and under each
    automatic rule (span F1, SA F1, contains English ref, contains either ref, Qwen2.5-72B judge), over the
    whole judged sample: items with identical answers count as ties for humans; languages weighted
    equally; 95% CIs from resampling shown items within language (N_BOOT)
  - how often each rule's per-item preference equals the human majority (shown items with a majority)
  - inter-annotator agreement: Fleiss' kappa over {first better, tie, second better} and Krippendorff's
    ordinal alpha
Writes metrics/human_xmrc_summary.json.
"""

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HE = ROOT / "human_eval"
sys.path.insert(0, str(HE))
sys.path.insert(0, str(ROOT / "analysis"))
from analyze_human_eval import fleiss_kappa, krippendorff_alpha_ordinal  # noqa: E402
from xmrc_analysis import contains  # noqa: E402

CONTRASTS = {"post": ("base70", "inst70"), "scale": ("base8", "base70")}
N_BOOT = 2000


def read_results(path, items):
    out = {}
    for row in csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"):
        n = int(re.search(r"\[item (\d+)\]", row["source"]).group(1))
        ranks = [int(row[c]) for c in ["system_A", "system_B", "system_C"]]
        out[n] = dict(zip(items[n]["columns"], ranks))
    return out


def sign(x):
    return int(np.sign(round(x, 9)))


def rule_scores(sysrec, pref, qref):
    p = sysrec["pred"]
    return {"span F1": sysrec["f1"], "SA F1": sysrec["f1_sa"], "contains English ref": contains(p, pref),
            "contains either ref": contains(p, pref + qref), "LLM judge": float(sysrec["judge"] == "YES")}


RULES = ["span F1", "SA F1", "contains English ref", "contains either ref", "LLM judge"]


def main():
    key = json.load(open(HE / "key_xmrc.json"))
    items = {it["item"]: it for it in key["items"]}
    files = sorted((HE / "results").glob("xmrc_*.tsv"))
    if not files:
        sys.exit("no results in human_eval/results/xmrc_*.tsv yet")
    ann = {p.stem[len("xmrc_"):]: read_results(p, items) for p in files}
    names = sorted(ann)
    done = sorted(set.intersection(*[set(v) for v in ann.values()]))
    langs = list(key["per_lang_sampled"])
    out = {"annotators": names, "n_items": len(done), "n_auto_tied": len(key["auto_tied"]), "contrasts": {}}
    rng = np.random.default_rng(7)
    for cname, (a, b) in CONTRASTS.items():
        prefs = {n: [sign(ann[x][n][a] - ann[x][n][b]) for x in names] for n in done}   # +1: b ranked better
        majority = {}
        for n, ps in prefs.items():
            top = Counter(ps).most_common()
            if len(top) == 1 or top[0][1] > top[1][1]:
                majority[n] = top[0][0]
        human_item = {n: float(np.mean(ps)) for n, ps in prefs.items()}   # mean over annotators
        rule_item = {}
        for r in RULES:
            rule_item[r] = {}
            for n in done:
                it = items[n]
                sa, sb = rule_scores(it["systems"][a], it["pref"], it["qref"])[r], rule_scores(it["systems"][b], it["pref"], it["qref"])[r]
                rule_item[r][n] = sign(sb - sa)
        tied_rule = {r: {l: [sign(rule_scores(t["systems"][b], t["pref"], t["qref"])[r] -
                                  rule_scores(t["systems"][a], t["pref"], t["qref"])[r])
                             for t in key["auto_tied"] if t["lang"] == l] for l in langs} for r in RULES}

        def net(per_item, tied_vals, pick=None):
            """Net win rate (%) over the whole judged sample, languages weighted equally."""
            vals = []
            for l in langs:
                shown = [n for n in done if items[n]["lang"] == l]
                if pick is not None:
                    shown = [shown[i] for i in pick[l]]
                n_s, n_d = key["per_lang_sampled"][l], key["per_lang_differ"][l]
                shown_mean = np.mean([per_item[n] for n in shown]) if shown else 0.0
                vals.append(100 * (shown_mean * n_d + sum(tied_vals[l])) / n_s)
            return float(np.mean(vals))

        by_lang = {l: [n for n in done if items[n]["lang"] == l] for l in langs}
        boots = [{l: rng.integers(0, len(by_lang[l]), len(by_lang[l])) for l in langs} for _ in range(N_BOOT)]
        zero = {l: [0] * sum(t["lang"] == l for t in key["auto_tied"]) for l in langs}

        def with_ci(per_item, tied_vals):
            bs = [net(per_item, tied_vals, pick) for pick in boots]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            return {"net": net(per_item, tied_vals), "lo": float(lo), "hi": float(hi)}

        res = {"human": with_ci(human_item, zero), "n_majority": len(majority),
               "human_majority_counts": {str(k): v for k, v in Counter(majority.values()).items()}}
        for r in RULES:
            res[r] = with_ci(rule_item[r], tied_rule[r])
            res[r]["agree_with_majority_pct"] = (100 * float(np.mean([rule_item[r][n] == majority[n] for n in majority]))
                                                 if majority else None)
        if len(names) > 1:
            cats = [[p + 1 for p in prefs[n]] for n in done]   # 0 a better, 1 tie, 2 b better
            res["fleiss_kappa"] = float(fleiss_kappa([[c.count(k) for k in range(3)] for c in cats]))
            res["krippendorff_alpha_ordinal"] = float(krippendorff_alpha_ordinal(cats, 3))
        out["contrasts"][cname] = res
    json.dump(out, open(ROOT / "metrics" / "human_xmrc_summary.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
