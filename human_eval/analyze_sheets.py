"""Analyze the main human evaluation (annotator sheets from build_assignments.py). Pre-registered analysis:
see human_eval/PREREGISTRATION.md.

Inputs: human_eval/results/harness_A<k>.csv and ranking_A<k>.csv (filled copies of the annotator sheets),
mapped back to batch rows through human_eval/annotators/assignment_key.json. A1 is the author; every
summary is also computed without A1.

Harness (batch: key_harness_strat.json). Per answer: correct if the mean over its annotators of
correctness mapped 4 -> 1, 3 -> 0.5, 1-2 -> 0 is >= 0.5; form = "just the answer" if at least half say y.
Answers any annotator flags as a reference problem are excluded (and counted). Per automatic rule (span F1,
SA F1, containment of either reference, LLM judge): agreement with humans in each group, and overall with
each group reweighted by population / labelled answers; humans' correct rate among answers the rule
accepts and rejects. Form: among human-correct answers, span F1's acceptance rate for "just the answer" vs.
full-sentence answers. Agreement: Krippendorff's ordinal alpha on 1-4 over all doubly labelled answers,
Fleiss' kappa (correct / not) on the shared answers.

Ranking (batch: key_xmrc.json). Per item and contrast (post-training: base70 -> inst70; scale: base8 ->
base70), the human preference is the mean over its annotators of +1 / 0 / -1. Reported: human net win rate
(%) over the labelled items with 95% bootstrap intervals (items resampled), each rule's net win rate on the
same items, and how often each rule's preference sign equals the human sign. Krippendorff's alpha on the
doubly ranked items.
Writes metrics/human_sheets_summary.json.
"""
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HE = ROOT / "human_eval"
sys.path.insert(0, str(HE))
sys.path.insert(0, str(ROOT / "analysis"))
from analyze_human_eval import fleiss_kappa, krippendorff_alpha_ordinal  # noqa: E402
from xmrc_analysis import contains  # noqa: E402
from hypothesis_stats import form_gap_bootstrap, stratified_bootstrap, stopping_rule  # noqa: E402

AUTHOR = "A1"
SCORE = {4: 1.0, 3: 0.5, 2: 0.0, 1: 0.0}
RULES = ["span F1", "SA F1", "containment", "LLM judge"]
CONTRASTS = {"post": ("base70", "inst70"), "scale": ("base8", "base70")}
N_BOOT = 2000


def accepts(r, model):
    a = r["auto"][model]
    return {"span F1": a["f1"] >= 0.5, "SA F1": a["f1_sa"] >= 0.5,
            "containment": bool(contains(r["pred"], r["pref"] + r["qref"])), "LLM judge": a["judge"] == "YES"}


def annotator_files(prefix):
    return {re.search(r"_(A\d+)\.csv$", p.name).group(1): p for p in sorted((HE / "results").glob(f"{prefix}_A*.csv"))}


# ------------------------------------------------------------------ harness
def harness_labels(assign):
    labels = defaultdict(list)          # batch row -> [(annotator, correct 1-4, form y/n, refprob)]
    for a, path in annotator_files("harness").items():
        for row in csv.DictReader(open(path, encoding="utf-8-sig")):
            c = row["correct? (1-4)"].strip()
            if not c:
                continue
            i = assign["harness"][a][int(row["row"]) - 1]
            labels[i].append((a, int(float(c)), row["just the answer? (y/n)"].strip().lower()[:1],
                              bool(row["reference problem? (x)"].strip())))
    return labels


def answer_units(use, rows, human):
    """(stratum, {rule: share of the answer's models whose verdict matches the human label}) per labelled answer."""
    units = []
    for i in use:
        r = rows[i]
        ag = {rule: float(np.mean([accepts(r, m)[rule] == human[i] for m in r["models"]])) for rule in RULES}
        units.append((r["stratum"], ag))
    return units


def harness_summary(labels, key, exclude=()):
    rows = {r["row"]: r for r in key["rows"]}
    pop = key["stratum_population"]
    lab = {i: [x for x in v if x[0] not in exclude] for i, v in labels.items()}
    lab = {i: v for i, v in lab.items() if v}
    flagged = [i for i, v in lab.items() if any(x[3] for x in v)]
    use = [i for i in lab if i not in flagged]
    human = {i: np.mean([SCORE[x[1]] for x in lab[i]]) >= 0.5 for i in use}
    form = {i: np.mean([x[2] == "y" for x in lab[i]]) >= 0.5 for i in use}
    nlab = defaultdict(int)
    for i in use:
        nlab[rows[i]["stratum"]] += 1
    w_item = {s: pop[s] / n for s, n in nlab.items()}
    out = {"n_answers": len(use), "n_reference_problem": len(flagged), "labelled_by_group": dict(nlab), "by_rule": {},
           "note_agreement_by_group": "per model-answer (an answer given by k models counts k times); the "
                                      "hypotheses block counts each distinct answer once, like the reweighted figure"}
    boot = stratified_bootstrap(answer_units(use, rows, human), pop)
    out["hypotheses"] = boot
    out["stopping_rule"] = stopping_rule(boot)
    for rule in RULES:
        per, num, den, acc, rej = defaultdict(list), 0.0, 0.0, [], []
        for i in use:
            r = rows[i]; w = w_item[r["stratum"]] / len(r["models"])
            for m in r["models"]:
                ok = accepts(r, m)[rule]
                per[r["stratum"]].append(ok == human[i])
                num += w * (ok == human[i]); den += w
                (acc if ok else rej).append((human[i], w))
        pct = lambda lst: 100 * sum(h * w for h, w in lst) / sum(w for _, w in lst) if lst else None
        out["by_rule"][rule] = {"agreement_by_group": {s: 100 * float(np.mean(v)) for s, v in per.items()},
                                "agreement_reweighted": 100 * num / den,
                                "pct_correct_among_accepted": pct(acc), "pct_correct_among_rejected": pct(rej)}
    corr = [i for i in use if human[i]]
    span_acc = lambda sel: (100 * float(np.mean([accepts(rows[i], m)["span F1"] for i in sel for m in rows[i]["models"]]))
                            if sel else None)
    out["span_f1_accepts_human_correct"] = {"just_the_answer": span_acc([i for i in corr if form[i]]),
                                            "full_sentence": span_acc([i for i in corr if not form[i]])}
    out["hypotheses"]["H3_form_gap"] = form_gap_bootstrap(
        [(bool(form[i]), [accepts(rows[i], m)["span F1"] for m in rows[i]["models"]]) for i in corr])
    multi = [[x[1] - 1 for x in lab[i]] for i in use if len(lab[i]) >= 2]
    if multi:
        out["krippendorff_alpha_ordinal"] = float(krippendorff_alpha_ordinal(multi, 4))
    return out


# ------------------------------------------------------------------ ranking
def ranking_summary(assign, key_items, exclude=()):
    items = {it["item"]: it for it in key_items}
    prefs = defaultdict(lambda: defaultdict(list))      # item -> contrast -> [annotator prefs]
    units = defaultdict(list)
    for a, path in annotator_files("ranking").items():
        if a in exclude:
            continue
        for row in csv.DictReader(open(path, encoding="utf-8-sig")):
            if not (row["rank A"] and row["rank B"] and row["rank C"]) or row["reference problem? (x)"].strip():
                continue
            i = assign["ranking"][a][int(row["item"]) - 1]
            ranks = dict(zip(items[i]["columns"], [int(row["rank A"]), int(row["rank B"]), int(row["rank C"])]))
            for c, (s, t) in CONTRASTS.items():
                prefs[i][c].append(int(np.sign(ranks[s] - ranks[t])))   # +1: t (the newer system) ranked better
            units[i].append(ranks)
    out = {"n_items": len(prefs), "contrasts": {}}
    if not prefs:
        return out
    ids = sorted(prefs)
    rng = np.random.default_rng(3)
    boots = [rng.integers(0, len(ids), len(ids)) for _ in range(N_BOOT)]
    for c, (s, t) in CONTRASTS.items():
        h = np.array([np.mean(prefs[i][c]) for i in ids])
        res = {"human_net": 100 * float(h.mean()),
               "human_net_ci": [float(x) for x in 100 * np.percentile([h[b].mean() for b in boots], [2.5, 97.5])]}
        for rule in RULES:
            def val(i, sysname):
                it = items[i]; sy = it["systems"][sysname]
                return {"span F1": sy["f1"], "SA F1": sy["f1_sa"], "LLM judge": float(sy["judge"] == "YES"),
                        "containment": contains(sy["pred"], it["pref"] + it["qref"])}[rule]
            rp = np.array([np.sign(val(i, t) - val(i, s)) for i in ids])
            res[rule] = {"net": 100 * float(rp.mean()), "sign_agrees_with_humans_pct": 100 * float(np.mean(rp == np.sign(h)))}
        out["contrasts"][c] = res
    multi = [[int(np.sign(u["base70"] - u["inst70"])) + 1 for u in units[i]] for i in ids if len(units[i]) >= 2]
    if multi:
        out["krippendorff_alpha_post_pref"] = float(krippendorff_alpha_ordinal(multi, 3))
    return out


def main():
    assign = json.load(open(HE / "annotators" / "assignment_key.json"))
    key = json.load(open(HE / "key_harness_strat.json"))
    xitems = json.load(open(HE / "key_xmrc.json"))["items"]
    labels = harness_labels(assign)
    out = {"annotators_harness": sorted(annotator_files("harness")), "annotators_ranking": sorted(annotator_files("ranking"))}
    if labels:
        out["harness"] = harness_summary(labels, key)
        out["harness_without_author"] = harness_summary(labels, key, exclude=(AUTHOR,))
        out["stopping_rule"] = {
            "verdict": out["harness_without_author"]["stopping_rule"]["verdict"],
            "applied_to": "independent annotators only (A1 excluded), per PREREGISTRATION.md",
            "without_author": out["harness_without_author"]["stopping_rule"],
            "all_annotators_for_information": out["harness"]["stopping_rule"],
            "verdicts_agree": out["harness"]["stopping_rule"]["verdict"] == out["harness_without_author"]["stopping_rule"]["verdict"]}
        shared = assign["shared_harness"]
        rows_sh = [[SCORE[x[1]] >= 0.5 for x in labels[i]] for i in shared if labels.get(i)]
        k = min(len(r) for r in rows_sh) if rows_sh else 0
        if k >= 2:
            out["fleiss_kappa_shared"] = float(fleiss_kappa([[r[:k].count(False), r[:k].count(True)] for r in rows_sh]))
    out["ranking"] = ranking_summary(assign, xitems)
    out["ranking_without_author"] = ranking_summary(assign, xitems, exclude=(AUTHOR,))
    json.dump(out, open(ROOT / "metrics" / "human_sheets_summary.json", "w"), indent=1)
    print(json.dumps(out, indent=1)[:5000])


if __name__ == "__main__":
    main()
