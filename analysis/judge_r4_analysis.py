"""Summarize the round-4 LLM-judge check (metrics/judge_r4.json from analysis/judge_round4.py).

harness  per model: harness F1, SA F1 and judge accuracy (% YES) on the same sampled items; Kendall's tau
         between the harness ranking and the judge ranking (does an independent criterion reorder models
         like SA F1 does?), and between SA and judge rankings; SA-vs-judge disagreement split by answer
         language (English vs other)
xmrc     Gao et al. Llama-3.1 runs: judge accuracy per model; post-training at 70B (Instruct minus base with
         the 8B prompt) and scale (70B base with the 8B prompt minus 8B base) under the judge, with
         paragraph-clustered bootstrap CIs
Writes metrics/judge_r4_summary.json.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
MOVE = 5
N_BOOT = 2000


def moved(a, b):
    return int((np.abs(stats.rankdata(-np.array(a)) - stats.rankdata(-np.array(b))) >= MOVE).sum())


def main():
    items = json.load(open(ROOT / "metrics" / "judge_r4.json"))
    out = {}
    # ------------------------------------------------------------------ harness
    h = [it for it in items if it["study"] == "harness"]
    by = defaultdict(list)
    for it in h:
        by[it["model"]].append(it)
    names = sorted(by)
    f1 = [100 * np.mean([x["f1"] for x in by[n]]) for n in names]
    sa = [100 * np.mean([x["f1_sa"] for x in by[n]]) for n in names]
    jd = [100 * np.mean([x["judge"] == "YES" for x in by[n]]) for n in names]
    sa_ok = np.array([x["f1_sa"] >= 0.5 for x in h]); j_ok = np.array([x["judge"] == "YES" for x in h])
    eng = np.array([bool(x["english"]) for x in h])
    def rates(sel):
        return {"n": int(sel.sum()), "agree": float(100 * (sa_ok[sel] == j_ok[sel]).mean()),
                "sa_miss": float(100 * (~sa_ok & j_ok & sel).sum() / max((j_ok & sel).sum(), 1)),
                "sa_false": float(100 * (sa_ok & ~j_ok & sel).sum() / max((~j_ok & sel).sum(), 1))}
    out["harness"] = {
        "n_models": len(names), "n_items_per_model": len(by[names[0]]),
        "tau_harness_judge": float(stats.kendalltau(f1, jd)[0]), "moved_harness_judge": moved(f1, jd),
        "tau_harness_sa": float(stats.kendalltau(f1, sa)[0]), "moved_harness_sa": moved(f1, sa),
        "tau_sa_judge": float(stats.kendalltau(sa, jd)[0]), "moved_sa_judge": moved(sa, jd),
        "agreement_english": rates(eng), "agreement_other": rates(~eng),
        "per_model": {n: {"f1": a, "sa": b, "judge": c} for n, a, b, c in zip(names, f1, sa, jd)}}
    # ------------------------------------------------------------------ xmrc
    x = [it for it in items if it["study"] == "xmrc"]
    en = {d["id"]: d["context"] for d in json.load(open(ROOT / "data" / "xquad_json" / "en.json"))}
    para = {c: i for i, c in enumerate(dict.fromkeys(en.values()))}
    acc = defaultdict(dict)
    for it in x:
        acc[it["model"]][(it["lang"], it["id"])] = float(it["judge"] == "YES")
    keys = sorted(acc["llama-3.1-base-8b"])
    cl = np.array([para[en[i]] for _, i in keys]); ids = np.unique(cl)
    cnts = np.array([(cl == i).sum() for i in ids])
    rng = np.random.default_rng(13)
    picks = rng.integers(0, len(ids), (N_BOOT, len(ids)))
    def contrast(a, b):
        d = 100 * np.array([acc[b][k] - acc[a][k] for k in keys])
        sums = np.array([d[cl == i].sum() for i in ids])
        boots = sums[picks].sum(1) / cnts[picks].sum(1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi)}
    out["xmrc"] = {"n_items": len(keys),
                   "judge_acc": {m: float(100 * np.mean(list(v.values()))) for m, v in acc.items()},
                   "post_70b_matched": contrast("llama-3.1-base-70b-p8b", "llama-3.1-instruct-70b"),
                   "scale_base_matched": contrast("llama-3.1-base-8b", "llama-3.1-base-70b-p8b"),
                   "post_70b_their_prompt": contrast("llama-3.1-base-70b", "llama-3.1-instruct-70b")}
    # scale minus post-training on the same items: (70B base - 8B base) - (70B Instruct - 70B base)
    d = 100 * np.array([(acc["llama-3.1-base-70b-p8b"][k] - acc["llama-3.1-base-8b"][k])
                        - (acc["llama-3.1-instruct-70b"][k] - acc["llama-3.1-base-70b-p8b"][k]) for k in keys])
    sums = np.array([d[cl == i].sum() for i in ids]); boots = sums[picks].sum(1) / cnts[picks].sum(1)
    out["xmrc"]["scale_minus_post_matched"] = {"diff": float(d.mean()), "lo": float(np.percentile(boots, 2.5)),
                                               "hi": float(np.percentile(boots, 97.5))}
    json.dump(out, open(ROOT / "metrics" / "judge_r4_summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out["harness"].items() if k != "per_model"}, indent=1))
    print(json.dumps(out["xmrc"], indent=1))


if __name__ == "__main__":
    main()
