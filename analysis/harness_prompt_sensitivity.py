"""Prompt and decoding sensitivity of the lm-evaluation-harness reordering (answers the panel point that our
intervals resample items only, with outputs fixed).

Same model set and score as harness_robustness.py: the 33 per-model runs (instruct models through their chat
template, base models without), forward MLQA over the non-Latin contexts (ar, zh, hi), a model's score being the
mean over the three languages of its per-language mean. Variants (harness_tasks/mlqa_sa/mlqa_sa_robust_*):
  stock  the harness prompt, greedy (results_scale/mlqa_sa_<name>, the headline runs)
  p2     "Read the passage and answer the question." + Passage/Question/Answer, greedy
  p3     "<context>\\n\\nQ: <question>\\nA:", greedy
  t07    the harness prompt, sampled at temperature 0.7
None of the prompts names an answer language. Runs: scripts/scale_vllm.sh with TASKS=mlqa_sa_robust_<v>,
OUTTAG=robust_<v> -> results_scale/robust_<v>_<name>/.

Per variant: mean SA gain, tau(span F1, SA F1) and models moving >= MOVE_THRESH places (the headline reordering,
recomputed under that variant), and how far the variant moves each ranking itself relative to stock
(tau between stock and variant span-F1 rankings, and between stock and variant SA rankings). A variant is
reported only if every model has it. Output: metrics/harness_prompt_sensitivity.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from scale_analysis import MOVE_THRESH, RES, configs, load_samples  # noqa: E402

LANGS = ["ar", "zh", "hi"]
VARIANTS = ["p2", "p3", "t07"]
OUT = ROOT / "metrics" / "harness_prompt_sensitivity.json"


def model_names():
    return [n for n, r in configs().items() if r["chat"] or r["kind"] == "base"]


def load_scores(task_dir, task_prefix):
    """(span F1, SA F1) x100 for one run, or None if any language is missing."""
    f1, sa = [], []
    for lang in LANGS:
        s = load_samples(task_dir, f"{task_prefix}_{lang}_en")
        if s is None:
            return None
        f1.append(np.mean([x["f1"] for x in s]))
        sa.append(np.mean([x["f1_sa"] for x in s]))
    return 100 * float(np.mean(f1)), 100 * float(np.mean(sa))


def moved(a, b):
    return int((np.abs(stats.rankdata(-np.asarray(a)) - stats.rankdata(-np.asarray(b))) >= MOVE_THRESH).sum())


def tau(a, b):
    return float(stats.kendalltau(a, b)[0])


def summarize(std_f1, std_sa, f1, sa):
    """Reordering within a variant, and how the variant moves each ranking relative to stock."""
    f1, sa = np.asarray(f1), np.asarray(sa)
    return {"mean_gain": float(np.mean(sa - f1)), "tau_f1_sa": tau(f1, sa), "moved_f1_sa": moved(f1, sa),
            "tau_f1_vs_stock": tau(std_f1, f1), "tau_sa_vs_stock": tau(std_sa, sa),
            "moved_f1_vs_stock": moved(std_f1, f1)}


def main():
    names = model_names()
    stock = {n: load_scores(RES / f"mlqa_sa_{n}", "mlqa_sa") for n in names}
    missing = [n for n, v in stock.items() if v is None]
    assert not missing, f"stock runs missing: {missing}"
    std_f1 = [stock[n][0] for n in names]
    std_sa = [stock[n][1] for n in names]
    out = {"n_models": len(names), "stock": summarize(std_f1, std_sa, std_f1, std_sa), "variants": {}}
    for v in VARIANTS:
        runs = {n: load_scores(RES / f"robust_{v}_{n}", f"mlqa_sa_robust_{v}") for n in names}
        absent = [n for n, r in runs.items() if r is None]
        if absent:
            print(f"{v}: {len(absent)} runs missing, skipped ({absent[:3]}...)", file=sys.stderr)
            continue
        out["variants"][v] = summarize(std_f1, std_sa, [runs[n][0] for n in names], [runs[n][1] for n in names])
    if out["variants"]:
        vals = list(out["variants"].values())
        out["range"] = {k: [min(x[k] for x in vals), max(x[k] for x in vals)]
                        for k in ("tau_f1_sa", "moved_f1_sa", "mean_gain", "tau_f1_vs_stock")}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), file=sys.stderr)


if __name__ == "__main__":
    main()
