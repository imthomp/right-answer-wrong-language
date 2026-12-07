"""Pre-registered hypothesis statistics for the harness human evaluation (see PREREGISTRATION.md).

Kept free of project data imports so the rules can be unit-tested (tests/test_hypothesis_stats.py) and
imported by analyze_sheets.py.
"""
from collections import defaultdict

import numpy as np

RULES = ["span F1", "SA F1", "containment", "LLM judge"]
N_BOOT = 2000
SA_DISPUTED = ["span-_sa+_cont+", "span-_sa+_cont-"]   # span F1 rejects, SA F1 accepts (H2; stopping rule)


def is_disputed(stratum):
    return not stratum.startswith("agree")


def pooled_agreement(units, pop, rule, strata):
    """Agreement (%) of `rule` with humans over `strata`, each stratum weighted by its population.
    units: list of (stratum, {rule: agreement in [0, 1] averaged over the models that gave the answer}).
    Within a stratum every labelled answer counts once (answer level, as in the reweighted overall figure)."""
    by = defaultdict(list)
    for s, ag in units:
        if s in strata:
            by[s].append(ag[rule])
    present = [s for s in strata if by[s]]
    if not present:
        return None
    total = sum(pop[s] for s in present)
    return 100 * sum(pop[s] * float(np.mean(by[s])) for s in present) / total


def stratified_bootstrap(units, pop, n_boot=N_BOOT, seed=11):
    """Point estimates and 95% percentile intervals for the pre-registered comparisons. Labelled answers are
    resampled within each stratum (so the population reweighting stays valid), and the same resample is used
    for every rule, so differences between rules are paired."""
    strata_all = sorted({s for s, _ in units})
    disputed = [s for s in strata_all if is_disputed(s)]
    sa_groups = [s for s in SA_DISPUTED if s in strata_all]
    by = defaultdict(list)
    for u in units:
        by[u[0]].append(u)

    def stats(us):
        st = {"H1_containment": pooled_agreement(us, pop, "containment", disputed),
              "H1_span": pooled_agreement(us, pop, "span F1", disputed),
              "H2_sa": pooled_agreement(us, pop, "SA F1", sa_groups),
              "H2_span": pooled_agreement(us, pop, "span F1", sa_groups)}
        st["H1_diff"] = None if None in (st["H1_containment"], st["H1_span"]) else st["H1_containment"] - st["H1_span"]
        st["H2_diff"] = None if None in (st["H2_sa"], st["H2_span"]) else st["H2_sa"] - st["H2_span"]
        for s in sa_groups:
            st[f"group_sa_{s}"] = pooled_agreement(us, pop, "SA F1", [s])
        return st

    point = stats(units)
    rng = np.random.default_rng(seed)
    draws = defaultdict(list)
    for _ in range(n_boot):
        sample = [by[s][j] for s in strata_all for j in rng.integers(0, len(by[s]), len(by[s]))]
        for k, v in stats(sample).items():
            if v is not None:
                draws[k].append(v)
    out = {}
    for k, v in point.items():
        ci = [float(x) for x in np.percentile(draws[k], [2.5, 97.5])] if draws[k] else None
        out[k] = {"estimate": v, "ci": ci}
    out["_strata"] = {"disputed": disputed, "sa_disputed": sa_groups,
                      "n_labelled": {s: len(by[s]) for s in strata_all}}
    return out


def is_just_the_answer(pred, refs):
    """Automatic answer form (fixed before any labels): "just the answer" if the answer, stripped, is at most twice
    as long in characters as the longer of its references (passage language and English). Full sentences, added
    explanation and rambling exceed it; a bare span, name or number with an "Answer:" prefix does not."""
    longest = max((len(r.strip()) for r in refs), default=0)
    return len(pred.strip()) <= 2 * longest


def form_gap_bootstrap(items, n_boot=N_BOOT, seed=13):
    """H3: among human-correct answers, span F1's acceptance rate (%) for "just the answer" minus longer answers
    (form from is_just_the_answer). items: list of (just_the_answer: bool, [span F1 accepts, one per model that gave the answer]). As in the point
    estimate, the rate is over model-answers; answers are resampled within each form group. Not part of the stopping rule."""
    groups = {True: [acc for f, acc in items if f], False: [acc for f, acc in items if not f]}

    def rate(answers):
        flat = [a for acc in answers for a in acc]
        return 100 * float(np.mean(flat)) if flat else None

    def gap(g):
        a, b = rate(g[True]), rate(g[False])
        return None if None in (a, b) else a - b

    point = {"just_the_answer": rate(groups[True]), "longer": rate(groups[False]), "gap": gap(groups)}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        g = {k: [v[j] for j in rng.integers(0, len(v), len(v))] if v else [] for k, v in groups.items()}
        d = gap(g)
        if d is not None:
            draws.append(d)
    point["gap_ci"] = [float(x) for x in np.percentile(draws, [2.5, 97.5])] if draws else None
    return point


def stopping_rule(boot):
    """Pre-registered rule: stop after A1-A5 if the 95% intervals of both paired differences (H1: containment minus
    span F1; H2: SA F1 minus span F1) exclude zero; otherwise add A6-A8 once. The SA-disputed groups' half-widths
    are reported for information only: all their answers are already in A1-A5, so continuing cannot change them."""
    def excludes_zero(key):
        ci = boot.get(key, {}).get("ci")
        return bool(ci) and (ci[0] > 0 or ci[1] < 0)
    widths = {k[len("group_sa_"):]: (v["ci"][1] - v["ci"][0]) / 2 for k, v in boot.items()
              if k.startswith("group_sa_") and v.get("ci")}
    conds = {"H1_diff_ci_excludes_zero": excludes_zero("H1_diff"),
             "H2_diff_ci_excludes_zero": excludes_zero("H2_diff")}
    stop = conds["H1_diff_ci_excludes_zero"] and conds["H2_diff_ci_excludes_zero"]
    return {"verdict": "stop" if stop else "continue (add A6-A8 once)", "conditions": conds,
            "info_sa_group_half_widths": widths}
