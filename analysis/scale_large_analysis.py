"""Larger-model extension of the at-scale harness study (scripts/scale_configs_large.tsv, run by
scripts/scale_vllm_large.sh with the same harness settings as the main study).

Does the English-answer gain shrink with scale? Per run: forward MLQA (English question, ar/zh/hi
passage) stock F1, SA F1, their difference (gain) and the English-answer rate, plus the closed-book
(passage emptied) SA F1. Compared with the same family's smaller runs from metrics/scale_summary.json.
Ranking: the main study's one-run-per-model set plus the larger models (base without, instruct with
chat template); Kendall's tau between stock and SA F1 and how many models move by MOVE_THRESH ranks.
The main study's numbers are untouched. Writes metrics/scale_large_summary.json.
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

from scale_analysis import NONLATIN, MOVE_THRESH, RES, load_samples, summarize_run

ROOT = Path(__file__).resolve().parent.parent


def configs():
    out = {}
    for l in open(ROOT / "scripts" / "scale_configs_large.tsv"):
        if l.strip() and not l.startswith("#"):
            name, model, chat, tp = l.rstrip("\n").split("\t")
            out[name] = {"model": model, "chat": chat == "1", "base": "Instruct" not in model,
                         "family": "Qwen" if model.startswith("Qwen") else "Llama",
                         "size_b": float(model.split("-")[-1 if "Instruct" not in model else -2].rstrip("B"))}
    return out


def closed_book(name):
    vals = []
    for lang in NONLATIN:
        s = load_samples(RES / f"mlqa_sa_cb_{name}", f"mlqa_sa_cb_{lang}_en")
        if s is None:
            return None
        vals.append(100 * np.mean([x["f1_sa"] for x in s]))
    return float(np.mean(vals))


def main():
    cfg = configs()
    main_sum = json.load(open(ROOT / "metrics" / "scale_summary.json"))
    runs = {}
    for name, meta in cfg.items():
        pl = summarize_run("mlqa_sa", name, NONLATIN)
        if pl is None:
            continue
        r = {k: float(np.mean([pl[l][k] for l in NONLATIN])) for k in ["f1", "f1_sa", "english_output"]}
        r["gain"] = r["f1_sa"] - r["f1"]
        r["closed_book_sa"] = closed_book(name)
        runs[name] = {**meta, **r}
    out = {"runs": runs}
    # same-family smaller runs from the main study (forward, non-Latin)
    small = {}
    for n, r in main_sum["runs"].items():
        if n.startswith(("qwen25_", "llama31_")) and "mlqa_sa_nonlatin" in r:
            g = r["mlqa_sa_nonlatin"]
            small[n] = {"f1": g["f1"], "f1_sa": g["f1_sa"], "gain": g["f1_sa"] - g["f1"],
                        "english_output": g["english_output"], "size_b": r["size_b"], "kind": r["kind"]}
    out["same_family_small"] = small
    # ranking with the larger models added (one run per model, as in the main study)
    per_model = main_sum["per_model_runs"]
    pool = {n: main_sum["runs"][n]["mlqa_sa_nonlatin"] for n in per_model if "mlqa_sa_nonlatin" in main_sum["runs"][n]}
    added = [n for n, r in runs.items() if r["chat"] or r["base"]]
    for n in added:
        pool[n] = {"f1": runs[n]["f1"], "f1_sa": runs[n]["f1_sa"]}
    names = list(pool)
    f1 = np.array([pool[n]["f1"] for n in names]); sa = np.array([pool[n]["f1_sa"] for n in names])
    shift = stats.rankdata(-f1) - stats.rankdata(-sa)
    out["ranking_with_large"] = {"n_models": len(names), "n_added": len(added), "kendall_tau": float(stats.kendalltau(f1, sa)[0]),
                                 "moving_5plus": int((np.abs(shift) >= MOVE_THRESH).sum()),
                                 "added_moving_5plus": int(sum(abs(shift[names.index(n)]) >= MOVE_THRESH for n in added))}
    # content credit (contains either reference), scored as in harness_robustness.py, same item set
    import harness_robustness as hr
    data = {n: hr.load_model(n) for n in names}
    std_ = np.array([hr.score(data[n], "f1") for n in names]); sa_ = np.array([hr.score(data[n], "sa") for n in names])
    cx_ = np.array([hr.score(data[n], "cx") for n in names])
    out["ranking_with_large"].update({"kendall_tau_cx": float(stats.kendalltau(std_, cx_)[0]), "moving_5plus_cx": hr.moved(std_, cx_),
                                      "kendall_tau_check": float(stats.kendalltau(std_, sa_)[0])})
    for n in runs:
        d = hr.load_model(n)
        runs[n]["cx"] = 100 * hr.score(d, "cx")
        runs[n]["median_chars"] = float(np.median([len(hr.pred_of(x)) for l in NONLATIN
                                                   for x in load_samples(RES / f"mlqa_sa_{n}", f"mlqa_sa_{l}_en")]))
        rank_std = int(stats.rankdata(-std_)[names.index(n)]) if n in names else None
        runs[n]["rank_std_of_pool"] = rank_std
        runs[n]["rank_cx_of_pool"] = int(stats.rankdata(-cx_)[names.index(n)]) if n in names else None
    big = [r for r in runs.values() if r["chat"] or r["base"]]
    if big:
        out["large_mean_gain"] = float(np.mean([r["gain"] for r in big]))
        out["large_max_gain"] = float(max(r["gain"] for r in big))
        out["large_min_gain"] = float(min(r["gain"] for r in big))
    json.dump(out, open(ROOT / "metrics" / "scale_large_summary.json", "w"), indent=1)
    for n, r in runs.items():
        cb = f"{r['closed_book_sa']:.1f}" if r["closed_book_sa"] is not None else "-"
        print(f"{n:24s} F1 {r['f1']:5.1f}  SA {r['f1_sa']:5.1f}  gain {r['gain']:+5.1f}  EN {r['english_output']:5.1f}%  CB-SA {cb}"
              f"  CX {r['cx']:5.1f}  chars {r['median_chars']:.0f}  rank std/cx {r['rank_std_of_pool']}/{r['rank_cx_of_pool']}")
    for n, r in sorted(small.items(), key=lambda x: (x[0].split("_")[0], x[1]["size_b"])):
        print(f"  small {n:22s} {r['kind']:24s} gain {r['gain']:+5.1f}  EN {r['english_output']:5.1f}%")
    print(json.dumps(out["ranking_with_large"]), out.get("large_mean_gain"))


if __name__ == "__main__":
    main()
