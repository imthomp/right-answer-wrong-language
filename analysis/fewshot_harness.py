"""Few-shot control for the harness study. NOT preregistered (added 2026-12-24).

The harness runs are zero-shot. Here the same 33 models answer the non-Latin MLQA tasks (ar, zh, hi; English question)
with 3 demonstrations from MLQA's validation split (same language pair, gold spans in the passage's language;
scripts/scale_vllm.sh with FEWSHOT=3, chat models as multi-turn). Demonstrations show the expected answer language and
form, so they test whether the prompt alone removes span F1's misranking.

Per model and setting (zero-shot from results_scale/mlqa_sa_<name>, 3-shot from results_scale/mlqa_sa_fs3_<name>):
span F1, EL F1, EL+CC (analysis/harness_robustness.py "default"), share of English answers, mean answer length.
Rankings are compared with Kendall's tau_b, including against the human-judged per-model accuracy of
analysis/human_model_level.py (120 items; models present in both). Writes metrics/fewshot_harness.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import harness_robustness as hr  # noqa: E402
from content_credit import contains  # noqa: E402

LANGS = hr.LANGS


def is_english(t):
    letters = [c for c in t if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) / len(letters) > 0.8


def stats(prefix, name):
    out = {k: [] for k in ["f1", "el", "default", "english", "length"]}
    for lang in LANGS:
        s = hr.load_samples(hr.RES / f"{prefix}_{name}", f"mlqa_sa_{lang}_en")
        if s is None:
            return None
        v = {k: [] for k in out}
        for x in s:
            p, d = hr.pred_of(x), x["doc"]
            refs = d["answers"] + d["alt_answers"]
            v["f1"].append(x["f1"])
            v["el"].append(x["f1_sa"])
            v["default"].append(max(x["f1_sa"], float(bool(contains(hr._first(p), refs)))))
            v["english"].append(float(is_english(p.strip())))
            v["length"].append(len(p.strip()))
        for k in out:
            out[k].append(float(np.mean(v[k])))
    return {k: (100 if k not in ("length",) else 1) * float(np.mean(v)) for k, v in out.items()}


def main():
    names = list(json.load(open(ROOT / "metrics" / "two_by_two.json"))["per_model"])
    human = {m: v["human"] for m, v in json.load(open(ROOT / "metrics" / "human_model_level.json"))["per_model"].items()}
    zs = {n: stats("mlqa_sa", n) for n in names}
    fs = {n: stats("mlqa_sa_fs3", n) for n in names}
    both = [n for n in names if zs[n] and fs[n]]
    tau = lambda a, b: float(kendalltau(a, b).statistic)
    col = lambda d, k: [d[n][k] for n in both]
    hm = [n for n in both if n in human]
    hcol = lambda d, k: [d[n][k] for n in hm]
    H = [human[n] for n in hm]
    out = {"n_models": len(both), "missing": [n for n in names if n not in both],
           "mean": {s: {k: float(np.mean(col(d, k))) for k in ["f1", "el", "default", "english", "length"]}
                    for s, d in [("zero_shot", zs), ("three_shot", fs)]},
           "gain_default_minus_f1": {s: float(np.mean(np.array(col(d, "default")) - np.array(col(d, "f1"))))
                                     for s, d in [("zero_shot", zs), ("three_shot", fs)]},
           "tau": {"fs_f1_vs_zs_f1": tau(col(fs, "f1"), col(zs, "f1")),
                   "fs_f1_vs_zs_default": tau(col(fs, "f1"), col(zs, "default")),
                   "fs_f1_vs_fs_default": tau(col(fs, "f1"), col(fs, "default")),
                   "fs_default_vs_zs_default": tau(col(fs, "default"), col(zs, "default"))},
           "tau_vs_human": {"n_models": len(hm),
                            "zs_f1": tau(H, hcol(zs, "f1")), "zs_default": tau(H, hcol(zs, "default")),
                            "fs_f1": tau(H, hcol(fs, "f1")), "fs_el": tau(H, hcol(fs, "el")),
                            "fs_default": tau(H, hcol(fs, "default"))},
           "per_model": {n: {"zero_shot": zs[n], "three_shot": fs[n]} for n in both}}
    # bootstrap over models for the human-tau differences (models are the unit here)
    rng = np.random.default_rng(31)
    d1, d2 = [], []
    for _ in range(2000):
        idx = rng.integers(0, len(hm), len(hm))
        h = [H[i] for i in idx]
        g = lambda d, k: [d[hm[i]][k] for i in idx]  # noqa: E731
        d1.append(tau(h, g(fs, "default")) - tau(h, g(fs, "f1")))
        d2.append(tau(h, g(zs, "default")) - tau(h, g(fs, "f1")))
    out["tau_vs_human"]["fs_default_minus_fs_f1_ci"] = [float(x) for x in np.nanpercentile(d1, [2.5, 97.5])]
    out["tau_vs_human"]["zs_default_minus_fs_f1_ci"] = [float(x) for x in np.nanpercentile(d2, [2.5, 97.5])]
    json.dump(out, open(ROOT / "metrics" / "fewshot_harness.json", "w"), indent=1)
    print({k: out[k] for k in ["n_models", "missing", "mean", "gain_default_minus_f1", "tau", "tau_vs_human"]})


if __name__ == "__main__":
    main()
