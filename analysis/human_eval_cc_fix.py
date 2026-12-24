"""Preregistered human evaluation, as registered and with the corrected content-credit rule.

The frozen analysis (human_eval/analyze_sheets.py, hash in PREREGISTRATION.md) imports `contains` from
analysis/xmrc_analysis.py. On 2026-12-24, after labelling and the registered analysis, that rule was fixed
(analysis/content_credit.py: references in unsegmented scripts are now matched as substrings). To keep the
registered result reproducible, this script:

  --registered  runs the frozen main() with the pre-fix rule (content_credit.contains_padded) patched in, which
                rewrites metrics/human_sheets_summary.json exactly as registered;
  (default)     computes the frozen harness_summary (A1 excluded) under both rules and writes the comparison to
                metrics/human_eval_cc_fix.json. Disclosed as a deviation; the strata are the sampled ones (not
                redrawn under the new rule), only each answer's content-credit verdict changes.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "human_eval"))
import content_credit  # noqa: E402
import xmrc_analysis  # noqa: E402

xmrc_analysis.contains = content_credit.contains_padded          # must precede the frozen import below
import analyze_sheets as A  # noqa: E402

assert A.contains is content_credit.contains_padded


def pick(s):
    h = s["hypotheses"]
    return {"H1_diff": h["H1_diff"], "H2_diff": h["H2_diff"], "H2_sa": h["H2_sa"], "H3_gap": h["H3_form_gap"],
            "verdict": s["stopping_rule"]["verdict"],
            "containment": s["by_rule"]["containment"], "n_answers": s["n_answers"]}


def main():
    if "--registered" in sys.argv:
        A.main()
        return
    assign = json.load(open(A.HE / "annotators" / "assignment_key.json"))
    key = json.load(open(A.HE / "key_harness_strat.json"))
    labels = A.harness_labels(assign)
    reg = A.harness_summary(labels, key, exclude=(A.AUTHOR,))
    stored = json.load(open(ROOT / "metrics" / "human_sheets_summary.json"))["harness_without_author"]
    assert reg["hypotheses"]["H1_diff"] == stored["hypotheses"]["H1_diff"], "registered run no longer reproduces"
    A.contains = content_credit.contains
    fixed = A.harness_summary(labels, key, exclude=(A.AUTHOR,))
    rows = {r["row"]: r for r in key["rows"]}
    changed = sum(content_credit.contains_padded(r["pred"], r["pref"] + r["qref"])
                  != content_credit.contains(r["pred"], r["pref"] + r["qref"]) for r in rows.values())
    out = {"registered": pick(reg), "fixed_rule": pick(fixed), "n_key_answers_whose_verdict_changes": changed,
           "n_key_answers": len(rows)}
    json.dump(out, open(ROOT / "metrics" / "human_eval_cc_fix.json", "w"), indent=1)
    print(json.dumps({k: (v if not isinstance(v, dict) else {x: v[x] for x in ("H1_diff", "H2_diff", "verdict")})
                      for k, v in out.items()}, indent=1, default=str))


if __name__ == "__main__":
    main()
