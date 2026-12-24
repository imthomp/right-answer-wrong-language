"""Human-evaluation sensitivity checks on the existing labels. NOT preregistered: added 2026-12-24, after
the registered analysis. Every check reuses the frozen functions of human_eval/analyze_sheets.py and
human_eval/hypothesis_stats.py; A1 (the author, who did not label) is excluded as in the registered analysis.
Content credit uses the registered (pre-fix) rule unless the key says "fixed_rule".

  question_cluster   H1/H2 with questions (MLQA ids; every language and answer of a question together) resampled
                     instead of answers within strata; stratum weights recomputed in each draw
  min_two_labels     H1/H2 on answers with at least two labels
  strict_4_only      H1/H2 with only a 4 counting as correct (4 -> 1, 1-3 -> 0; correct if the mean >= 0.5)
  h3_weighted        H3 (span F1 acceptance of human-correct answers, "just the answer" vs longer) with every answer
                     weighted by its stratum's population / labelled answers, as H1/H2 are
  cc_precision_form  content credit's precision (population-weighted share of human-correct answers among those it
                     accepts), by answer form
  precision_recall   per score: population-weighted precision and recall against the human labels, with intervals
  rejected_correct   answers every automatic score rejects (agree_wrong) that humans judge correct: share and a
                     breakdown by answer form, answer script and language
Writes metrics/human_eval_sensitivity.json.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "human_eval"))
import content_credit  # noqa: E402
import xmrc_analysis  # noqa: E402

xmrc_analysis.contains = content_credit.contains_padded          # registered rule; must precede the frozen import
import analyze_sheets as A  # noqa: E402
import hypothesis_stats as H  # noqa: E402

N_BOOT, SEED = 2000, 17
STRICT = {4: 1.0, 3: 0.0, 2: 0.0, 1: 0.0}


def prepare(labels, key, score=A.SCORE, min_labels=1):
    rows = {r["row"]: r for r in key["rows"]}
    lab = {i: [x for x in v if x[0] != A.AUTHOR] for i, v in labels.items()}
    lab = {i: v for i, v in lab.items() if len(v) >= min_labels}
    flagged = {i for i, v in lab.items() if any(x[2] for x in v)}
    use = [i for i in lab if i not in flagged]
    human = {i: np.mean([score[x[1]] for x in lab[i]]) >= 0.5 for i in use}
    return rows, lab, use, human


def hyp(boot):
    return {k: boot[k] for k in ("H1_diff", "H1_containment", "H1_span", "H2_diff", "H2_sa", "H2_span")}


def question_cluster(rows, use, human, pop):
    units = dict(zip(use, A.answer_units(use, rows, human), strict=True))
    by_q = defaultdict(list)
    for i in use:
        by_q[rows[i]["id"]].append(units[i])
    qids = sorted(by_q)

    def stats(us):
        strata = sorted({s for s, _ in us})
        disputed = [s for s in strata if H.is_disputed(s)]
        sa = [s for s in H.SA_DISPUTED if s in strata]
        c, sp = H.pooled_agreement(us, pop, "containment", disputed), H.pooled_agreement(us, pop, "span F1", disputed)
        s2, sp2 = H.pooled_agreement(us, pop, "SA F1", sa), H.pooled_agreement(us, pop, "span F1", sa)
        return {"H1_diff": c - sp, "H2_sa": s2, "H2_diff": s2 - sp2}

    point = stats([u for q in qids for u in by_q[q]])
    rng = np.random.default_rng(SEED)
    draws = defaultdict(list)
    for _ in range(N_BOOT):
        for k, v in stats([u for j in rng.integers(0, len(qids), len(qids)) for u in by_q[qids[j]]]).items():
            draws[k].append(v)
    return {"n_questions": len(qids), **{k: {"estimate": v, "ci": [float(x) for x in np.percentile(draws[k], [2.5, 97.5])]}
                                         for k, v in point.items()}}


def weights(rows, use, pop):
    n = defaultdict(int)
    for i in use:
        n[rows[i]["stratum"]] += 1
    return {i: pop[rows[i]["stratum"]] / n[rows[i]["stratum"]] for i in use}


def h3_weighted(rows, use, human, pop):
    corr = [i for i in use if human[i]]
    form = {i: H.is_just_the_answer(rows[i]["pred"], rows[i]["pref"] + rows[i]["qref"]) for i in corr}
    acc = {i: float(np.mean([A.accepts(rows[i], m)["span F1"] for m in rows[i]["models"]])) for i in corr}
    by_s = defaultdict(list)
    for i in corr:
        by_s[rows[i]["stratum"]].append(i)

    def gap(sel):
        w = weights(rows, use, pop)
        rate = lambda f: 100 * sum(w[i] * acc[i] for i in sel if form[i] == f) / sum(w[i] for i in sel if form[i] == f)
        return rate(True), rate(False)

    jt, lg = gap(corr)
    rng = np.random.default_rng(SEED)
    d = []
    for _ in range(N_BOOT):
        s = [by_s[k][j] for k in by_s for j in rng.integers(0, len(by_s[k]), len(by_s[k]))]
        a, b = gap(s)
        d.append(a - b)
    return {"just_the_answer": jt, "longer": lg, "gap": jt - lg, "gap_ci": [float(x) for x in np.percentile(d, [2.5, 97.5])],
            "n_correct": len(corr), "n_just": sum(form.values())}


def cc_precision_form(rows, use, human, pop):
    w = weights(rows, use, pop)
    out = {}
    for f, name in [(True, "just_the_answer"), (False, "longer")]:
        num = den = 0.0
        n = 0
        for i in use:
            r = rows[i]
            if H.is_just_the_answer(r["pred"], r["pref"] + r["qref"]) != f:
                continue
            for m in r["models"]:
                if A.accepts(r, m)["containment"]:
                    num += w[i] * human[i] / len(r["models"]); den += w[i] / len(r["models"]); n += 1
        out[name] = {"precision": 100 * num / den if den else None, "n_model_answers_accepted": n}
    return out


def precision_recall(rows, use, human, pop):
    """Per rule, population-weighted over model-answers (as analyze_sheets' agreement): precision = share of accepted
    answers humans judge correct; recall = share of human-correct answers the rule accepts. 95% intervals from
    resampling labelled answers within strata."""
    by_s = defaultdict(list)
    for i in use:
        by_s[rows[i]["stratum"]].append(i)
    acc = {i: {rule: [A.accepts(rows[i], m)[rule] for m in rows[i]["models"]] for rule in A.RULES} for i in use}

    def pr(sel):
        n = defaultdict(int)
        for i in sel:
            n[rows[i]["stratum"]] += 1
        out = {}
        for rule in A.RULES:
            tp = ap = hp = 0.0
            for i in sel:
                w = pop[rows[i]["stratum"]] / n[rows[i]["stratum"]] / len(rows[i]["models"])
                for a in acc[i][rule]:
                    ap += w * a; tp += w * a * human[i]; hp += w * human[i]
            out[rule] = (100 * tp / ap, 100 * tp / hp)
        return out

    point = pr(use)
    rng = np.random.default_rng(SEED)
    draws = defaultdict(list)
    for _ in range(N_BOOT):
        sel = [by_s[k][j] for k in by_s for j in rng.integers(0, len(by_s[k]), len(by_s[k]))]
        for rule, (p, r) in pr(sel).items():
            draws[rule].append((p, r))
    res = {}
    for rule, (p, r) in point.items():
        d = np.array(draws[rule])
        res[rule] = {"precision": p, "precision_ci": [float(x) for x in np.percentile(d[:, 0], [2.5, 97.5])],
                     "recall": r, "recall_ci": [float(x) for x in np.percentile(d[:, 1], [2.5, 97.5])]}
    return res


def is_english(t):
    letters = [c for c in t if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) / len(letters) > 0.8


def rejected_correct(rows, lab, use, human):
    aw = [i for i in use if rows[i]["stratum"] == "agree_wrong"]
    hc = [i for i in aw if human[i]]
    br = lambda f: {k: sum(f(i) == k for i in hc) for k in sorted({f(i) for i in hc}, key=str)}
    tot = lambda f: {k: sum(f(i) == k for i in aw) for k in sorted({f(i) for i in aw}, key=str)}
    form = lambda i: "just_the_answer" if H.is_just_the_answer(rows[i]["pred"], rows[i]["pref"] + rows[i]["qref"]) else "longer"
    script = lambda i: "english" if is_english(rows[i]["pred"]) else "other"
    lang = lambda i: rows[i]["lang"]
    return {"n_labelled": len(aw), "n_human_correct": len(hc), "pct_human_correct": 100 * len(hc) / len(aw),
            "correct_by_form": br(form), "labelled_by_form": tot(form),
            "correct_by_script": br(script), "labelled_by_script": tot(script),
            "correct_by_lang": br(lang), "labelled_by_lang": tot(lang),
            "mean_label_of_correct": float(np.mean([np.mean([x[1] for x in lab[i]]) for i in hc]))}


def main():
    assign = json.load(open(A.HE / "annotators" / "assignment_key.json"))
    key = json.load(open(A.HE / "key_harness_strat.json"))
    pop = key["stratum_population"]
    labels = A.harness_labels(assign)
    rows, lab, use, human = prepare(labels, key)
    out = {"note": "not preregistered; see module docstring", "rule": "registered (pre-fix) content-credit rule"}
    out["primary_for_reference"] = hyp(H.stratified_bootstrap(A.answer_units(use, rows, human), pop))
    out["question_cluster"] = question_cluster(rows, use, human, pop)
    r2, _, u2, h2 = prepare(labels, key, min_labels=2)
    out["min_two_labels"] = {"n_answers": len(u2), **hyp(H.stratified_bootstrap(A.answer_units(u2, r2, h2), pop))}
    r4, _, u4, h4 = prepare(labels, key, score=STRICT)
    out["strict_4_only"] = hyp(H.stratified_bootstrap(A.answer_units(u4, r4, h4), pop))
    out["h3_weighted"] = h3_weighted(rows, use, human, pop)
    out["cc_precision_form"] = cc_precision_form(rows, use, human, pop)
    out["rejected_correct"] = rejected_correct(rows, lab, use, human)
    out["precision_recall"] = precision_recall(rows, use, human, pop)
    n_lab = [len(lab[i]) for i in use]
    out["label_counts"] = {"n_answers": len(use), "one_label": sum(n == 1 for n in n_lab),
                           "two_or_more": sum(n >= 2 for n in n_lab), "pct_one_label": 100 * float(np.mean([n == 1 for n in n_lab])),
                           "n_questions": len({rows[i]["id"] for i in use})}
    A.contains = content_credit.contains
    out["fixed_rule"] = {"primary": hyp(H.stratified_bootstrap(A.answer_units(use, rows, human), pop)),
                         "question_cluster": question_cluster(rows, use, human, pop),
                         "cc_precision_form": cc_precision_form(rows, use, human, pop),
                         "precision_recall": precision_recall(rows, use, human, pop)}
    json.dump(out, open(ROOT / "metrics" / "human_eval_sensitivity.json", "w"), indent=1)
    short = lambda d: {k: (round(v["estimate"], 1), [round(x, 1) for x in v["ci"]]) if isinstance(v, dict) and "ci" in v else v
                       for k, v in d.items()}
    for k in ["primary_for_reference", "question_cluster", "min_two_labels", "strict_4_only"]:
        print(k, short(out[k]))
    for k in ["h3_weighted", "cc_precision_form", "rejected_correct", "label_counts"]:
        print(k, out[k])
    print("fixed_rule", {k: short(v) if k != "cc_precision_form" else v for k, v in out["fixed_rule"].items()})


if __name__ == "__main__":
    main()
