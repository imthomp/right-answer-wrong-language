"""Current-model check (scripts/scale_configs_current.tsv: Llama-3.3-70B-Instruct and Qwen3-235B-A22B-Instruct-2507,
run by scripts/scale_vllm_large.sh with CONFIGS set, same harness settings as the 39-model pool).

Does the English-answer gain still appear in newer, stronger models? Per run, on the forward non-Latin MLQA tasks
(English question, ar/zh/hi passage): span F1, SA F1, gain, English-answer rate, content credit (either reference)
and closed-book SA F1, scored exactly as in analysis/scale_large_analysis.py. The pool (analysis/plot_ranking_shift.py)
is not changed; each run's rank is where it would land if inserted into it alone. Main-study comparison: the
pool's mean gain. Writes metrics/current_models_summary.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import harness_robustness as hr  # noqa: E402
from plot_ranking_shift import pool  # noqa: E402
from scale_analysis import NONLATIN, summarize_run  # noqa: E402
from scale_large_analysis import closed_book  # noqa: E402


def configs():
    out = {}
    for line in open(ROOT / "scripts" / "scale_configs_current.tsv"):
        if line.strip() and not line.startswith("#"):
            name, model, chat, _ = line.rstrip("\n").split("\t")
            out[name] = {"model": model, "chat": chat == "1"}
    return out


def rank_in(values, x):
    return int(stats.rankdata(-np.append(values, x))[-1])


def main():
    names, _ = pool()
    data = {n: hr.load_model(n) for n in names}
    P = {m: np.array([100 * hr.score(data[n], m) for n in names]) for m in ("f1", "sa", "cx")}
    out = {"pool_n": len(names), "pool_mean_gain": float((P["sa"] - P["f1"]).mean()), "runs": {}}
    for name, meta in configs().items():
        pl = summarize_run("mlqa_sa", name, NONLATIN)
        d = hr.load_model(name)
        assert pl is not None and d is not None, f"missing results for {name}"
        r = {k: float(np.mean([pl[lang][k] for lang in NONLATIN])) for k in ["f1", "f1_sa", "english_output"]}
        r.update(meta)
        r["gain"] = r["f1_sa"] - r["f1"]
        r["cx"] = 100 * hr.score(d, "cx")
        r["closed_book_sa"] = closed_book(name)
        r["rank_std_in_pool"] = rank_in(P["f1"], 100 * hr.score(d, "f1"))
        r["rank_sa_in_pool"] = rank_in(P["sa"], 100 * hr.score(d, "sa"))
        r["rank_cx_in_pool"] = rank_in(P["cx"], r["cx"])
        out["runs"][name] = r
        print(f"{name:24s} F1 {r['f1']:5.1f} SA {r['f1_sa']:5.1f} gain {r['gain']:+5.1f} EN {r['english_output']:5.1f}% "
              f"CX {r['cx']:5.1f} CB {r['closed_book_sa']:.1f} rank std/sa/cx of {len(names) + 1}: "
              f"{r['rank_std_in_pool']}/{r['rank_sa_in_pool']}/{r['rank_cx_in_pool']}")
    print("pool mean gain", round(out["pool_mean_gain"], 1))
    json.dump(out, open(ROOT / "metrics" / "current_models_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
