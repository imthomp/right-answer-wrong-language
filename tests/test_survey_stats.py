"""Integrity checks for analysis/survey_stats.py (synthetic records; no network, no survey data needed)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import survey_stats as ss  # noqa: E402


def _data():
    screened = [{"title": f"T{i}"} for i in range(4)]
    citations = [{"year": 2023}, {"year": 2026}, {"year": 2024}]
    cands = [{"n": "0", "title": "T0", "decision": "first_pass"}, {"n": "1", "title": "T1", "decision": "same_language"},
             {"n": "2", "title": "T2", "decision": "second_pass"}, {"n": "3", "title": "T3", "decision": "duplicate_of_0"}]
    coding = [{"n": "0", "pass": "first", "title": "T0", "eligible": "yes", "answer_lang_handling": "none_found",
               "conclusion_at_risk": "confirmed"},
              {"n": "2", "pass": "second", "title": "T2", "eligible": "yes", "answer_lang_handling": "measured",
               "conclusion_at_risk": "no"}]
    return citations, screened, cands, coding


def test_counts():
    out = ss.summarize(*_data())
    assert (out["n_records"], out["n_screened"], out["n_candidates"], out["n_duplicates"]) == (3, 4, 2, 1)
    assert (out["n_eligible"], out["n_handled"], out["n_unhandled"]) == (2, 1, 1)
    assert out["at_risk"]["confirmed"] == 1 and out["year_min"] == 2023


def test_fabricated_coding_row_fails():
    c, s, k, cod = _data()
    cod.append({"n": "1", "pass": "first", "title": "T1", "eligible": "yes", "answer_lang_handling": "none_found",
                "conclusion_at_risk": "confirmed"})
    with pytest.raises(AssertionError):
        ss.summarize(c, s, k, cod)


def test_title_mismatch_fails():
    c, s, k, cod = _data()
    cod[0]["title"] = "Something else"
    with pytest.raises(AssertionError):
        ss.summarize(c, s, k, cod)


def test_unknown_code_fails():
    c, s, k, cod = _data()
    cod[1]["conclusion_at_risk"] = "maybe"
    with pytest.raises(AssertionError):
        ss.summarize(c, s, k, cod)
