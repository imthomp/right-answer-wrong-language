"""Model-level check of the harness rankings against human judgments. NOT preregistered: added 2026-12-24,
after the registered analysis.

The stratified human batch (human_eval/build_harness_batch_strat.py) covers N_ITEMS seeded items of the
judged harness sample. Every model's answer to those items falls into one stratum; answers in the disputed strata
were all labelled, and the agree_correct / agree_wrong strata were sampled. For each model we estimate the share
of its answers that annotators judge correct: a labelled answer counts with its own label, an unlabelled one with
its stratum's labelled mean (agree_* answers were sampled; a few disputed answers sat only on the two sheets that
were never returned, so they are missing by sheet assignment, not by content). Answers flagged for a reference problem
are dropped. We then rank models by this human accuracy and compare the ranking with each automatic score's
ranking on the same answers (Kendall's tau_b), with intervals from resampling items.

The batch is rebuilt from metrics/judge_r4.json with the builder's own code and seed, and asserted to match the
stored key row for row. Content credit uses the registered rule (as the strata do) and, separately, the fixed rule.
Writes metrics/human_model_level.json.
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "human_eval"))
sys.path.insert(0, str(ROOT / "src"))
import content_credit  # noqa: E402
import xmrc_analysis  # noqa: E402

xmrc_analysis.contains = content_credit.contains_padded          # registered rule; must precede the frozen imports
import analyze_sheets as A  # noqa: E402
import build_harness_batch_strat as B  # noqa: E402
from harness_robustness import _first  # noqa: E402
from human_eval_sensitivity import prepare  # noqa: E402

B.contains = content_credit.contains_padded
N_BOOT, SEED = 2000, 23


def rebuild():
    by = defaultdict(list)
    for x in json.load(open(ROOT / "metrics" / "judge_r4.json")):
        if x["study"] == "harness":
            by[(x["lang"], x["id"])].append(x)
    rng = random.Random("harness-human-strat-2026")
    items = []
    for lang in B.NAME:
        ks = sorted(k for k in by if k[0] == lang)
        rng.shuffle(ks)
        items += ks[:B.N_ITEMS_PER_LANG]
    return items, by


SCORES = ["f1", "span", "sa", "cont", "cont_fixed", "default", "judge"]
ACCEPT = ["span", "sa", "cont", "cont_fixed", "default", "judge"]
STRICT = {4: 1.0, 3: 0.0, 2: 0.0, 1: 0.0}


def records(score_map):
    """One record per (model, item) answer, with its own human label (None if unlabelled) and its stratum."""
    key = json.load(open(A.HE / "key_harness_strat.json"))
    items, by = rebuild()
    assert [tuple(k) for k in key["items"]] == [tuple(k) for k in items], "item sample differs from the key"
    assign = json.load(open(A.HE / "annotators" / "assignment_key.json"))
    rows, lab, use, human = prepare(A.harness_labels(assign), key, score=score_map)
    flagged = set(lab) - set(use)
    row_of = {(r["lang"], r["id"], B.same_key(r["pred"])): r["row"] for r in key["rows"]}
    # the builder's distinct-answer groups (stratum set by the group's first answer, as when sampling)
    groups = B.answers_for(items, by)
    assert dict(Counter(g["stratum"] for g in groups)) == key["stratum_population"], "population differs from the key"
    group_of = {(g["lang"], g["id"], m): g for g in groups for m in g["models"]}
    recs = []
    for lang, qid in items:
        for x in by[(lang, qid)]:
            g = group_of[(lang, qid, x["model"])]
            s = g["stratum"]
            r = row_of.get((lang, qid, B.same_key(g["pred"])))
            if r is not None:
                assert rows[r]["stratum"] == s and rows[r]["pred"] == g["pred"], f"group mismatch for row {r}"
                if r in flagged:
                    continue
            label = float(human[r]) if r is not None and r in human else None
            refs = x["pref"] + x["qref"]
            recs.append({"model": x["model"], "item": (lang, qid), "label": label, "stratum": s,
                         "first": _first(x["pred"]), "refs": refs,
                         "src": "label" if label is not None else ("imputed" if s.startswith("agree") else "imputed_unreturned"),
                         "disputed": not s.startswith("agree"),
                         "span": float(x["f1"] >= 0.5), "f1": x["f1"], "sa": x["f1_sa"],
                         "cont": float(bool(content_credit.contains_padded(x["pred"], refs))),
                         "cont_fixed": float(bool(content_credit.contains(x["pred"], refs))),
                         # recommended default: max(EL F1, reference in the answer's first sentence), fixed rule
                         "default": max(x["f1_sa"], float(bool(content_credit.contains(_first(x["pred"]), refs)))),
                         "judge": {"YES": 1.0, "NO": 0.0}.get(x.get("judge"), np.nan)})
    return recs


def fill(rs, override=None):
    """Human value per record: its label, else the labelled mean of its stratum WITHIN rs (so a bootstrap draw
    re-estimates the stratum means too). override: {stratum: fixed value} for sensitivity checks."""
    m = defaultdict(list)
    for r in rs:
        if r["label"] is not None:
            m[r["stratum"]].append(r["label"])
    m = {k: float(np.mean(v)) for k, v in m.items()}
    m.update(override or {})
    return [r["label"] if r["label"] is not None and not (override and r["stratum"] in override) else m[r["stratum"]]
            for r in rs]


def _stratum_only(rs):
    """Human value = labelled mean of the stratum for EVERY record, labelled or not."""
    m = defaultdict(list)
    for r in rs:
        if r["label"] is not None:
            m[r["stratum"]].append(r["label"])
    m = {k: float(np.mean(v)) for k, v in m.items()}
    return [m[r["stratum"]] for r in rs]


def per_model(rs, h):
    acc = defaultdict(lambda: defaultdict(list))
    for r, hv in zip(rs, h, strict=True):
        acc[r["model"]]["human"].append(hv)
        for k in SCORES:
            acc[r["model"]][k].append(r[k])
    return {m: {k: float(np.nanmean(v)) for k, v in d.items()} for m, d in acc.items()}


def taus(pm):
    ms = sorted(pm)
    h = [pm[m]["human"] for m in ms]
    t = {k: float(kendalltau(h, [pm[m][k] for m in ms]).statistic) for k in SCORES}
    t["cont_minus_f1"], t["sa_minus_f1"] = t["cont"] - t["f1"], t["sa"] - t["f1"]
    t["cont_fixed_minus_f1"] = t["cont_fixed"] - t["f1"]
    t["default_minus_f1"] = t["default"] - t["f1"]
    return t


def pr(rs, h):
    """Precision / recall pooled over model outputs (not distinct answer strings); accept = score >= 0.5."""
    h = np.array(h)
    o = {}
    for k in ACCEPT:
        a = np.array([r[k] for r in rs])
        ok = ~np.isnan(a)
        acc = a[ok] >= 0.5
        o[k] = {"precision": 100 * float(h[ok][acc].mean()), "recall": 100 * float((h[ok] * acc).sum() / h[ok].sum())}
    # credit a score adds beyond span F1: share of those outputs judged correct (the informative comparison, since
    # every output span F1 accepts is also accepted by EL F1 and by EL+CC)
    span = np.array([r["span"] for r in rs]) >= 0.5
    for k in ["sa", "default"]:
        add = (np.array([r[k] for r in rs]) >= 0.5) & ~span
        o[k]["added_share"] = 100 * float(add.mean())
        o[k]["added_precision"] = 100 * float(h[add].mean())
    return o


def analyse(recs, keep=lambda r: True, override=None, with_pr=False):
    rs0 = [r for r in recs if keep(r)]
    bi = defaultdict(list)
    for r in rs0:
        bi[r["item"]].append(r)
    its = sorted(bi)
    h0 = fill(rs0, override)
    point_t = taus(per_model(rs0, h0))
    point_p = pr(rs0, h0) if with_pr else None
    rng = np.random.default_rng(SEED)
    dt, dp = defaultdict(list), defaultdict(list)
    for _ in range(N_BOOT):
        rs = [r for j in rng.integers(0, len(its), len(its)) for r in bi[its[j]]]
        h = fill(rs, override)
        for k, v in taus(per_model(rs, h)).items():
            dt[k].append(v)
        if with_pr:
            for k, v in pr(rs, h).items():
                for m, x in v.items():
                    dp[(k, m)].append(x)
    q = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    out = {"n_answers": len(rs0), "tau_vs_human": {k: {"estimate": point_t[k], "ci": q(dt[k])} for k in point_t}}
    if with_pr:
        out["precision_recall"] = {k: {m: {"estimate": point_p[k][m], "ci": q(dp[(k, m)])} for m in point_p[k]}
                                   for k in point_p}
    return out, per_model(rs0, h0)


def length_caps(recs, caps=(None, 150, 100, 60, 40)):
    """EL+CC with an extra length cap: the first sentence may exceed the longest reference by at most `cap`
    characters. Per-output precision/recall against humans (point estimates)."""
    h = np.array(fill(recs))
    out = {}
    for cap in caps:
        acc = np.array([max(r["sa"], float(bool(content_credit.contains(r["first"], r["refs"]))
                                          and (cap is None or len(r["first"]) <= cap + max(len(x) for x in r["refs"]))))
                        >= 0.5 for r in recs])
        out["none" if cap is None else str(cap)] = {"precision": 100 * float(h[acc].mean()),
                                                     "recall": 100 * float((h * acc).sum() / h.sum())}
    return out


def main():
    recs = records(A.SCORE)
    main_res, pm = analyse(recs, with_pr=True)
    rank = lambda k: {m: int(1 + sum(pm[o][k] > pm[m][k] for o in pm)) for m in pm}
    rk = {k: rank(k) for k in ["human", "f1", "sa", "cont", "cont_fixed", "default"]}
    aw = [r["label"] for r in recs if r["stratum"] == "agree_wrong" and r["label"] is not None]
    out = {"note": "not preregistered; see module docstring",
           "n_models": len(pm), "n_items": len({r["item"] for r in recs}), "n_answers": len(recs),
           "pct_labelled": 100 * float(np.mean([r["src"] == "label" for r in recs])),
           "pct_imputed_unreturned": 100 * float(np.mean([r["src"] == "imputed_unreturned" for r in recs])),
           "agree_wrong_rate": 100 * float(np.mean(aw)),
           "main": main_res,
           # sensitivity: only a 4 counts as correct; answers every score rejects assumed all wrong
           "strict_4_only": analyse(records(STRICT))[0],
           "agree_wrong_zero": analyse(recs, override={"agree_wrong": 0.0})[0],
           # no stratum imputation: only disputed answers with a human label (selected by disagreement, so a
           # robustness row, not an independent validation)
           "disputed_labelled_only": analyse(recs, keep=lambda r: r["disputed"] and r["label"] is not None)[0],
           "base_rate": 100 * float(np.mean(fill(recs))),
           "length_caps": length_caps(recs),
           # circularity checks: every label replaced by its stratum's labelled mean (only stratum means are human input);
           # no human input at all (correct iff EL F1 or content credit accepts)
           "stratum_means_only": taus(per_model(recs, _stratum_only(recs))),
           "no_labels": taus(per_model(recs, [float(r["sa"] >= 0.5 or r["cont_fixed"] >= 0.5) for r in recs])),
           "per_model": {m: {**pm[m], **{f"rank_{k}": rk[k][m] for k in rk}} for m in pm},
           "mean_human_minus_f1": float(np.mean([pm[m]["human"] - pm[m]["f1"] for m in pm])) * 100}
    json.dump(out, open(ROOT / "metrics" / "human_model_level.json", "w"), indent=1)
    print({k: out[k] for k in ["n_models", "n_items", "n_answers", "pct_labelled", "pct_imputed_unreturned",
                               "agree_wrong_rate", "mean_human_minus_f1", "base_rate", "length_caps"]})
    for blk in ["main", "strict_4_only", "agree_wrong_zero", "disputed_labelled_only"]:
        t = out[blk]["tau_vs_human"]
        print(blk, {k: (round(v["estimate"], 2), [round(x, 2) for x in v["ci"]]) for k, v in t.items()})
    print("stratum_means_only", {k: round(v, 2) for k, v in out["stratum_means_only"].items()})
    print("no_labels", {k: round(v, 2) for k, v in out["no_labels"].items()})
    for k, v in out["main"]["precision_recall"].items():
        print(f"P/R per output {k}: P {v['precision']['estimate']:.1f} {[round(x, 1) for x in v['precision']['ci']]} "
              f"R {v['recall']['estimate']:.1f} {[round(x, 1) for x in v['recall']['ci']]}")


if __name__ == "__main__":
    main()
