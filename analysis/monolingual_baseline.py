"""Monolingual baseline for the harness study (second neutral review): how much of the reordering is
answer form, which affects any extractive span metric on chat models, rather than answer language?

The same one-run-per-model set as the main study runs the stock lm-evaluation-harness mlqa_en_en task
(English question, English passage; scripts/scale_vllm.sh with TASKS=mlqa_en_en). Answer language cannot
matter there, so the reordering between span F1 and containment of the reference is the answer-form
effect alone. It is compared with the cross-lingual forward tasks (ar/zh/hi passages, English question):
  form only        span F1 vs. containment of the passage-language reference
  form + language  span F1 vs. containment of either reference
Kendall tau and models moving MOVE_THRESH+ places, over the models with all runs available.
Writes metrics/monolingual_baseline.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from scale_analysis import configs, load_samples, RES, MOVE_THRESH  # noqa: E402
from harness_robustness import contains, pred_of  # noqa: E402


def moved(a, b):
    return int((np.abs(stats.rankdata(-a) - stats.rankdata(-b)) >= MOVE_THRESH).sum())


def main():
    cfg = configs()
    names = [n for n, r in cfg.items() if r["chat"] or r["kind"] == "base"]
    rows = {}
    for n in names:
        s = load_samples(RES / f"mlqa_en_en_{n}", "mlqa_en_en")
        if s is None:
            continue
        en_f1 = 100 * np.mean([x["f1"] for x in s])
        en_cx = 100 * np.mean([contains(pred_of(x), x["doc"]["answers"]) for x in s])
        f1s, cns, cxs = [], [], []
        for l in ["ar", "zh", "hi"]:
            t = load_samples(RES / f"mlqa_sa_{n}", f"mlqa_sa_{l}_en")
            f1s.append(100 * np.mean([x["f1"] for x in t]))
            cns.append(100 * np.mean([contains(pred_of(x), x["doc"]["answers"]) for x in t]))
            cxs.append(100 * np.mean([contains(pred_of(x), x["doc"]["answers"] + x["doc"]["alt_answers"]) for x in t]))
        rows[n] = {"en_f1": en_f1, "en_contains": en_cx, "x_f1": np.mean(f1s), "x_cn": np.mean(cns), "x_cx": np.mean(cxs)}
    m = sorted(rows)
    a = lambda k: np.array([rows[n][k] for n in m])
    out = {"n_models": len(m),
           "mono_tau_f1_contains": float(stats.kendalltau(a("en_f1"), a("en_contains"))[0]),
           "mono_moved": moved(a("en_f1"), a("en_contains")),
           "mono_gain": float((a("en_contains") - a("en_f1")).mean()),
           "xling_tau_form": float(stats.kendalltau(a("x_f1"), a("x_cn"))[0]), "xling_moved_form": moved(a("x_f1"), a("x_cn")),
           "xling_tau_form_lang": float(stats.kendalltau(a("x_f1"), a("x_cx"))[0]), "xling_moved_form_lang": moved(a("x_f1"), a("x_cx")),
           "per_model": {n: {k: float(v) for k, v in rows[n].items()} for n in m}}
    json.dump(out, open(ROOT / "metrics" / "monolingual_baseline.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "per_model"}, indent=1))


if __name__ == "__main__":
    main()
