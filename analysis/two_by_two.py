"""Answer language vs. answer length in the harness study: a 2x2 of what the score credits (added 2026-12-24:
separates the answer-language effect from the answer-length effect).

                         long answers not credited          long answers credited
  other language no      span F1 (harness)                  content credit, passage-language reference (cn)
  other language yes     SA F1                              content credit, either reference (cx)

Per cell, over the one-run-per-model set of analysis/harness_robustness.py (chat template for chat models, plain
prompt for base models; same items and languages): mean score, mean gain over span F1, Kendall tau with the span
F1 ranking, and models moving MOVE_THRESH+ places. Effects: language at fixed length handling (SA - F1, cx - cn),
length at fixed language handling (cn - F1, cx - SA). 95% percentile intervals from 2,000 paired item resamples
(seed 7, as in harness_robustness.py). English-only row: stock mlqa_en_en, where only the length column can differ
(from the same samples as analysis/monolingual_baseline.py). Writes metrics/two_by_two.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from harness_robustness import LANGS, contains, load_model, moved, pred_of  # noqa: E402
from scale_analysis import RES, configs, load_samples  # noqa: E402

N_BOOT, SEED = 2000, 7
CELLS = {"f1": "span F1", "sa": "SA F1", "cn": "content credit (passage-language reference)",
         "cx": "content credit (either reference)"}
EFFECTS = {"language_given_short": ("sa", "f1"), "language_given_long": ("cx", "cn"),
           "length_given_one_language": ("cn", "f1"), "length_given_either_language": ("cx", "sa")}


def ci(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def main():
    cfg = configs()
    names = [n for n, r in cfg.items() if r["chat"] or r["kind"] == "base"]
    data = {n: load_model(n) for n in names}
    names = [n for n in names if data[n] is not None]
    ref = data[names[0]]

    def table(idx=None):
        return {k: 100 * np.array([np.mean([(data[n][l][k] if idx is None else data[n][l][k][idx[l]]).mean()
                                            for l in LANGS]) for n in names]) for k in CELLS}

    pt = table()
    rng = np.random.default_rng(SEED)
    boots = [table({l: rng.integers(0, len(ref[l]["id"]), len(ref[l]["id"])) for l in LANGS}) for _ in range(N_BOOT)]
    out = {"n_models": len(names), "languages": LANGS, "cells": {}, "effects": {}}
    for k, label in CELLS.items():
        out["cells"][k] = {"label": label, "mean": float(pt[k].mean()), "gain_vs_f1": float((pt[k] - pt["f1"]).mean()),
                           "gain_ci": ci([(b[k] - b["f1"]).mean() for b in boots]),
                           "tau_vs_f1": float(stats.kendalltau(pt["f1"], pt[k])[0]),
                           "tau_ci": ci([stats.kendalltau(b["f1"], b[k])[0] for b in boots]),
                           "moved_vs_f1": moved(pt["f1"], pt[k])}
    for e, (a, b) in EFFECTS.items():
        out["effects"][e] = {"gain": float((pt[a] - pt[b]).mean()), "gain_ci": ci([(x[a] - x[b]).mean() for x in boots]),
                             "tau": float(stats.kendalltau(pt[b], pt[a])[0]), "moved": moved(pt[b], pt[a])}
    out["interaction"] = float(((pt["cx"] - pt["cn"]) - (pt["sa"] - pt["f1"])).mean())
    # sensitivity of the cx cell: first sentence only (length cap) and no one-character substring matches
    for k in ("cx_first", "cx_min2", "default"):
        v = 100 * np.array([np.mean([data[n][l][k].mean() for l in LANGS]) for n in names])
        out[k] = {"mean": float(v.mean()), "gain_vs_f1": float((v - pt["f1"]).mean()),
                  "tau_vs_f1": float(stats.kendalltau(pt["f1"], v)[0]), "tau_vs_cx": float(stats.kendalltau(pt["cx"], v)[0]),
                  "moved_vs_f1": moved(pt["f1"], v)}
    # nested content credit: max(graded F1 cell, binary containment), so length credit only ever adds credit
    nest = {"cn": "f1", "cx": "sa"}
    nv = {k: 100 * np.array([np.mean([np.maximum(data[n][l][k], data[n][l][g]).mean() for l in LANGS]) for n in names])
          for k, g in nest.items()}
    out["nested"] = {k: {"mean": float(v.mean()), "gain_vs_f1": float((v - pt["f1"]).mean()),
                         "tau_vs_f1": float(stats.kendalltau(pt["f1"], v)[0]), "moved_vs_f1": moved(pt["f1"], v)}
                     for k, v in nv.items()}
    out["nested"]["interaction"] = float(((nv["cx"] - nv["cn"]) - (pt["sa"] - pt["f1"])).mean())

    en = {}
    for n in names:
        s = load_samples(RES / f"mlqa_en_en_{n}", "mlqa_en_en")
        if s is not None:
            en[n] = (100 * np.mean([x["f1"] for x in s]), 100 * np.mean([contains(pred_of(x), x["doc"]["answers"]) for x in s]))
    m = sorted(en)
    f, c = np.array([en[n][0] for n in m]), np.array([en[n][1] for n in m])
    out["english_only"] = {"n_models": len(m), "f1_mean": float(f.mean()), "contains_mean": float(c.mean()),
                           "length_gain": float((c - f).mean()), "tau": float(stats.kendalltau(f, c)[0]),
                           "moved": moved(f, c)}
    out["per_model"] = {n: {k: float(pt[k][i]) for k in CELLS} for i, n in enumerate(names)}
    json.dump(out, open(ROOT / "metrics" / "two_by_two.json", "w"), indent=1)
    for k, v in out["cells"].items():
        print(f"{k}: mean {v['mean']:.1f} gain {v['gain_vs_f1']:+.1f} {[round(x, 1) for x in v['gain_ci']]} "
              f"tau {v['tau_vs_f1']:.2f} {[round(x, 2) for x in v['tau_ci']]} moved {v['moved_vs_f1']}")
    for k, v in out["effects"].items():
        print(f"{k}: gain {v['gain']:+.1f} {[round(x, 1) for x in v['gain_ci']]} tau {v['tau']:.2f} moved {v['moved']}")
    print("interaction", round(out["interaction"], 1), "english_only", out["english_only"])
    print("cx_first", out["cx_first"], "cx_min2", out["cx_min2"], "default", out["default"])
    print("nested", out["nested"])


if __name__ == "__main__":
    main()
