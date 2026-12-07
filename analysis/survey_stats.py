"""Counts for the systematic search of published conclusions exposed to answer-language scoring (Appendix
app:survey). Feeds the Survey* macros (generate_macros_v2.py).

Pipeline (scripts/survey/): fetch_citations.py -> metrics/survey/citations.json (OpenAlex works citing MLQA, XQuAD or
XOR QA, 2023+) -> screen.py -> metrics/survey/screened.json (keyword screen on title and abstract) -> candidate
selection, one decision per screened record in analysis/survey_candidates.csv (first pass, second pass after an audit
of the exclusions, or an exclusion reason) -> fetch_fulltext.py -> coding of each candidate's full text in
analysis/survey_coding.csv.

Checks (fail loudly): every candidate row traces to the screened record with the same index and title; the
candidate log covers every screened record exactly once; the coding sheet holds exactly the candidates; codes come
from the fixed vocabularies below.
Output: metrics/survey_summary.json.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SURVEY = ROOT / "metrics" / "survey"
CANDIDATES = ROOT / "analysis" / "survey_candidates.csv"
CODING = ROOT / "analysis" / "survey_coding.csv"
OUT = ROOT / "metrics" / "survey_summary.json"

ELIGIBLE = {"yes", "no", "no_fulltext"}
AT_RISK = {"confirmed", "plausible_strong", "plausible_minor", "no_hidden", "no_direction", "no", "unclear"}
# Handling codes that mean the paper requires, measures, credits or translates the answer language.
HANDLED = {"required_by_task", "required_by_prompt", "required_and_noted", "required_and_measured", "measured",
           "measured_separately", "measured_and_judged", "measured_and_mitigated", "mitigated_translate_pred",
           "mitigated_judge", "mitigated_aliases", "credits_any_language", "back_translates_output",
           "back_translates_output_and_judge", "acknowledged_by_authors"}
UNHANDLED = {"none_found", "none_found_for_QA"}


def load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def summarize(citations, screened, candidates, coding):
    assert len(candidates) == len(screened), "candidate log must cover every screened record"
    assert [int(c["n"]) for c in candidates] == list(range(len(screened))), "candidate log out of order"
    for c in candidates:
        assert c["title"] == screened[int(c["n"])]["title"], f"title mismatch at screened #{c['n']}"
    picked = {c["n"]: c["decision"] for c in candidates if c["decision"] in ("first_pass", "second_pass")}
    assert {r["n"] for r in coding} == set(picked), "coding sheet must hold exactly the full-text candidates"
    for r in coding:
        assert r["pass"] == picked[r["n"]].split("_")[0], f"pass mismatch for #{r['n']}"
        assert r["title"] == screened[int(r["n"])]["title"], f"coding title mismatch for #{r['n']}"
        assert r["eligible"] in ELIGIBLE, r
        if r["eligible"] == "yes":
            assert r["conclusion_at_risk"] in AT_RISK, r
            assert r["answer_lang_handling"] in HANDLED | UNHANDLED, r
    dec = Counter(c["decision"] for c in candidates)
    elig = [r for r in coding if r["eligible"] == "yes"]
    risk = Counter(r["conclusion_at_risk"] for r in elig)
    years = [w["year"] for w in citations]
    return {
        "n_records": len(citations), "year_min": min(years), "year_max": max(years),
        "n_screened": len(screened),
        "n_duplicates": sum(v for k, v in dec.items() if k.startswith("duplicate_of_")),
        "n_first_pass": dec["first_pass"], "n_second_pass": dec["second_pass"],
        "n_candidates": len(picked),
        "n_no_fulltext": sum(r["eligible"] == "no_fulltext" for r in coding),
        "n_read": sum(r["eligible"] != "no_fulltext" for r in coding),
        "n_ineligible": sum(r["eligible"] == "no" for r in coding),
        "n_eligible": len(elig),
        "n_handled": sum(r["answer_lang_handling"] in HANDLED for r in elig),
        "n_unhandled": sum(r["answer_lang_handling"] in UNHANDLED for r in elig),
        "at_risk": {k: risk[k] for k in sorted(AT_RISK)},
        "exclusions": {k: v for k, v in sorted(dec.items()) if k not in ("first_pass", "second_pass")},
    }


def main():
    out = summarize(json.load(open(SURVEY / "citations.json")), json.load(open(SURVEY / "screened.json")),
                    load_csv(CANDIDATES), load_csv(CODING))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), file=sys.stderr)


if __name__ == "__main__":
    main()
