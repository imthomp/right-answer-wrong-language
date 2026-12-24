"""Leave-one-annotator-out robustness for the human evaluation (pre-registered as a reported robustness check).

Re-runs the frozen primary analysis (human_eval/analyze_sheets.harness_summary, unchanged) once per annotator,
each time without that annotator (and without the author, who did not label). Reports H1, H2 and H3 per run and
their range. Writes metrics/human_eval_loo.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HE = ROOT / "human_eval"
sys.path.insert(0, str(HE))
sys.path.insert(0, str(ROOT / "analysis"))
import content_credit  # noqa: E402
import xmrc_analysis  # noqa: E402

xmrc_analysis.contains = content_credit.contains_padded   # the registered rule (see analysis/human_eval_cc_fix.py)
from analyze_sheets import AUTHOR, annotator_files, harness_labels, harness_summary  # noqa: E402

KEYS = {"H1_diff": ("hypotheses", "H1_diff"), "H2_diff": ("hypotheses", "H2_diff"),
        "H2_sa": ("hypotheses", "H2_sa"), "H3_gap": ("hypotheses", "H3_form_gap")}


def pick(summary):
    out = {}
    for name, (a, b) in KEYS.items():
        v = summary[a][b]
        out[name] = {"estimate": v["gap"], "ci": v["gap_ci"]} if name == "H3_gap" else v
    out["n_answers"] = summary["n_answers"]
    return out


def main():
    assign = json.load(open(HE / "annotators" / "assignment_key.json"))
    key = json.load(open(HE / "key_harness_strat.json"))
    labels = harness_labels(assign)
    runs = {a: pick(harness_summary(labels, key, exclude=(AUTHOR, a))) for a in sorted(annotator_files("harness"))}
    full = pick(harness_summary(labels, key, exclude=(AUTHOR,)))
    rng = {k: {"min_estimate": min(r[k]["estimate"] for r in runs.values()),
               "max_estimate": max(r[k]["estimate"] for r in runs.values()),
               "min_ci_low": min(r[k]["ci"][0] for r in runs.values())} for k in KEYS}
    out = {"full": full, "leave_one_out": runs, "range": rng}
    json.dump(out, open(ROOT / "metrics" / "human_eval_loo.json", "w"), indent=1)
    print(json.dumps(rng, indent=1))


if __name__ == "__main__":
    main()
