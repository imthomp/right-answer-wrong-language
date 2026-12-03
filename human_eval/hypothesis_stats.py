"""Pre-registered hypothesis statistics for the harness human evaluation (see PREREGISTRATION.md).

Kept free of project data imports so the rules can be unit-tested (tests/test_hypothesis_stats.py) and
imported by analyze_sheets.py.
"""
from collections import defaultdict

import numpy as np

RULES = ["span F1", "SA F1", "containment", "LLM judge"]
N_BOOT = 2000
SA_DISPUTED = ["span-_sa+_cont+", "span-_sa+_cont-"]   # span F1 rejects, SA F1 accepts (H2; stopping rule)
STOP_HALF_WIDTH = 8.0                                   # stopping rule: SA-disputed group intervals within +/-8 points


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


def stopping_rule(boot):
    """Pre-registered rule: stop after A1-A5 if the 95% intervals of both differences exclude zero and every
    SA-disputed group's agreement interval is no wider than +/-8 points (half-width). In those groups span F1
    and SA F1 agreements are complements, so the half-width is the same for either rule."""
    def excludes_zero(key):
        ci = boot.get(key, {}).get("ci")
        return bool(ci) and (ci[0] > 0 or ci[1] < 0)
    widths = {k[len("group_sa_"):]: (v["ci"][1] - v["ci"][0]) / 2 for k, v in boot.items()
              if k.startswith("group_sa_") and v.get("ci")}
    conds = {"H1_diff_ci_excludes_zero": excludes_zero("H1_diff"),
             "H2_diff_ci_excludes_zero": excludes_zero("H2_diff"),
             "sa_group_half_widths": widths,
             "sa_groups_within_8_points": bool(widths) and len(widths) == len(SA_DISPUTED)
                                          and all(w <= STOP_HALF_WIDTH for w in widths.values())}
    stop = conds["H1_diff_ci_excludes_zero"] and conds["H2_diff_ci_excludes_zero"] and conds["sa_groups_within_8_points"]
    return {"verdict": "stop" if stop else "continue (add A6-A8 once)", "conditions": conds}


