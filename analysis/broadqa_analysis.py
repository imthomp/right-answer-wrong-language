"""Answer form beyond MLQA: does span/EM scoring misrank generative models on other lm-evaluation-harness
QA tasks? Same one-run-per-model set as the main harness study, stock tasks and settings
(scripts/scale_vllm.sh with TASKS=xquad,drop,coqa,triviaqa OUTTAG=broadqa).

Per task, each model's harness score (XQuAD and CoQA, DROP: F1; TriviaQA: exact match) is compared with
content credit: the answer contains a normalized gold answer (any alias; for DROP, all spans of one gold
answer). Reported per task: mean gap (containment minus harness score), Kendall tau between the two
rankings and models moving MOVE_THRESH+ places. XQuAD is also split into English and the other 11
languages (same-language question and passage, so answer language cannot matter).
Writes metrics/broadqa_summary.json.
"""
import ast
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from scale_analysis import configs, load_samples, RES, MOVE_THRESH  # noqa: E402
from harness_robustness import contains, pred_of, _cnorm  # noqa: E402

XQ = ["ar", "de", "el", "en", "es", "hi", "ro", "ru", "th", "tr", "vi", "zh"]


def targets(x):
    t = x.get("target")
    if isinstance(t, str) and t.startswith("["):
        try:
            t = ast.literal_eval(t)
        except (ValueError, SyntaxError):
            pass
    return t if isinstance(t, list) else [t]


def drop_contains(pred, doc):
    p = _cnorm(pred)
    for ans in doc["answers"]:
        spans = [a for a in (ans if isinstance(ans, (list, tuple)) else [ans]) if str(a).strip()]
        if spans and all(_cnorm(str(s)).strip() and _cnorm(str(s)) in p for s in spans):
            return 1.0
    return 0.0


def moved(a, b):
    return int((np.abs(stats.rankdata(-a) - stats.rankdata(-b)) >= MOVE_THRESH).sum())


def score_run(name):
    d = RES / f"broadqa_{name}"
    out = {}
    xs = {}
    for l in XQ:
        s = load_samples(d, f"xquad_{l}")
        if s is None:
            return None
        xs[l] = (100 * np.mean([x["f1"] for x in s]),
                 100 * np.mean([contains(pred_of(x), x["doc"]["answers"]["text"]) for x in s]))
    out["xquad"] = tuple(np.mean([xs[l][k] for l in XQ]) for k in (0, 1))
    out["xquad_en"] = xs["en"]
    out["xquad_other"] = tuple(np.mean([xs[l][k] for l in XQ if l != "en"]) for k in (0, 1))
    s = load_samples(d, "drop")
    out["drop"] = (100 * np.mean([x["f1"] for x in s]), 100 * np.mean([drop_contains(pred_of(x), x["doc"]) for x in s]))
    s = load_samples(d, "coqa")
    out["coqa"] = (100 * np.mean([x["f1"] for x in s]), 100 * np.mean([contains(pred_of(x), targets(x)) for x in s]))
    s = load_samples(d, "triviaqa")
    out["triviaqa"] = (100 * np.mean([x["exact_match"] for x in s]), 100 * np.mean([contains(pred_of(x), targets(x)) for x in s]))
    return out


def main():
    cfg = configs()
    names = [n for n, r in cfg.items() if r["chat"] or r["kind"] == "base"]
    runs = {n: r for n in names if (r := score_run(n)) is not None}
    m = sorted(runs)
    summary = {"n_models": len(m), "tasks": {}}
    for task in ["xquad", "xquad_en", "xquad_other", "drop", "coqa", "triviaqa"]:
        a = np.array([runs[n][task][0] for n in m]); b = np.array([runs[n][task][1] for n in m])
        summary["tasks"][task] = {"tau": float(stats.kendalltau(a, b)[0]), "moved": moved(a, b),
                                  "mean_gap": float((b - a).mean()), "max_gap": float((b - a).max()),
                                  "max_gap_model": m[int((b - a).argmax())]}
    summary["per_model"] = {n: {t: [float(v) for v in runs[n][t]] for t in runs[n]} for n in m}
    json.dump(summary, open(ROOT / "metrics" / "broadqa_summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_model"}, indent=1))


if __name__ == "__main__":
    main()
