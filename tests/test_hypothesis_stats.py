"""Tests for the pre-registered hypothesis statistics (human_eval/hypothesis_stats.py)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "human_eval"))
from hypothesis_stats import SA_DISPUTED, pooled_agreement, stopping_rule, stratified_bootstrap  # noqa: E402

CORE_A, CORE_B = SA_DISPUTED
CONT_ONLY, SPAN_ONLY = "span-_sa-_cont+", "span+_sa+_cont-"


def unit(stratum, span, sa, cont, judge=0.5):
    return (stratum, {"span F1": span, "SA F1": sa, "containment": cont, "LLM judge": judge})


def test_pooled_agreement_reweights_by_population():
    units = [unit(CONT_ONLY, 0, 0, 1)] * 4 + [unit(SPAN_ONLY, 1, 1, 0)] * 4
    # equal labelled counts, but CONT_ONLY is three times as common in the population
    pop = {CONT_ONLY: 300, SPAN_ONLY: 100}
    assert pooled_agreement(units, pop, "containment", [CONT_ONLY, SPAN_ONLY]) == pytest.approx(75.0)
    assert pooled_agreement(units, pop, "span F1", [CONT_ONLY, SPAN_ONLY]) == pytest.approx(25.0)


def test_pooled_agreement_none_without_labelled_strata():
    assert pooled_agreement([unit(CONT_ONLY, 0, 0, 1)], {CONT_ONLY: 5}, "span F1", [CORE_A]) is None


def test_paired_difference_is_exact_when_every_answer_in_a_stratum_agrees():
    # humans call every answer correct; within each stratum all answers behave alike, so there is no spread.
    # containment rejects CORE_B answers, so it disagrees there: H1 = (100 + 50 + 0) / 200 = 75 points.
    units = ([unit(CONT_ONLY, 0, 0, 1)] * 20 + [unit(CORE_A, 0, 1, 1)] * 20 + [unit(CORE_B, 0, 1, 0)] * 20)
    pop = {CONT_ONLY: 100, CORE_A: 50, CORE_B: 50}
    b = stratified_bootstrap(units, pop, n_boot=200)
    assert b["H1_diff"]["estimate"] == pytest.approx(75.0)
    assert b["H1_diff"]["ci"] == pytest.approx([75.0, 75.0])
    assert b["H2_diff"]["ci"] == pytest.approx([100.0, 100.0])


def test_identical_rules_give_zero_width_difference():
    # span F1 and containment agree with humans on exactly the same answers -> paired difference is always 0
    units = [unit(CONT_ONLY, x, x, x) for x in [0, 1] * 15] + [unit(CORE_A, x, 1 - x, x) for x in [0, 1] * 15]
    b = stratified_bootstrap(units, {CONT_ONLY: 60, CORE_A: 40}, n_boot=200)
    assert b["H1_diff"]["ci"] == pytest.approx([0.0, 0.0])


def test_sa_and_span_agreements_are_complements_in_sa_disputed_groups():
    units = [unit(CORE_A, 1 - x, x, x) for x in [1] * 30 + [0] * 10]
    b = stratified_bootstrap(units, {CORE_A: 40}, n_boot=300)
    assert b["H2_sa"]["estimate"] + b["H2_span"]["estimate"] == pytest.approx(100.0)
    lo, hi = b[f"group_sa_{CORE_A}"]["ci"]
    assert lo < 75 < hi


def _boot(h1, h2, widths=(6, 7)):
    b = {"H1_diff": {"ci": h1}, "H2_diff": {"ci": h2}}
    for s, w in zip(SA_DISPUTED, widths):
        b[f"group_sa_{s}"] = {"ci": [50 - w, 50 + w]}
    return b


@pytest.mark.parametrize("h1,h2,verdict", [
    ([10, 40], [5, 30], "stop"),
    ([-3, 40], [5, 30], "continue"),        # H1 interval includes zero
    ([10, 40], [-1, 30], "continue"),       # H2 interval includes zero
    ([10, 40], [-30, -5], "stop"),          # excluding zero in either direction counts
    (None, [5, 30], "continue"),            # no interval (e.g. no labelled answers)
])
def test_stopping_rule(h1, h2, verdict):
    assert stopping_rule(_boot(h1, h2))["verdict"].startswith(verdict)


def test_group_widths_are_information_only():
    r = stopping_rule(_boot([10, 40], [5, 30], widths=(6, 11)))
    assert r["verdict"] == "stop"
    assert r["info_sa_group_half_widths"][SA_DISPUTED[1]] == pytest.approx(11)


def test_form_gap_matches_point_estimate_and_is_exact_when_groups_are_uniform():
    from hypothesis_stats import form_gap_bootstrap
    items = [(True, [True, True])] * 5 + [(False, [False])] * 4     # just-answer always accepted, sentences never
    b = form_gap_bootstrap(items, n_boot=200)
    assert b["just_the_answer"] == 100 and b["longer"] == 0 and b["gap"] == 100
    assert b["gap_ci"] == pytest.approx([100.0, 100.0])


def test_form_gap_counts_model_answers_and_handles_a_missing_group():
    from hypothesis_stats import form_gap_bootstrap
    b = form_gap_bootstrap([(True, [True, False, False]), (False, [True])], n_boot=50)
    assert b["just_the_answer"] == pytest.approx(100 / 3) and b["longer"] == 100
    none = form_gap_bootstrap([(True, [True])], n_boot=50)
    assert none["gap"] is None and none["gap_ci"] is None


def test_is_just_the_answer_uses_twice_the_longer_reference():
    from hypothesis_stats import is_just_the_answer
    refs = ["淡水", "fresh water"]                               # longer reference: 11 characters
    assert is_just_the_answer("fresh water", refs)
    assert is_just_the_answer("Answer: fresh water", refs)      # 19 <= 22
    assert not is_just_the_answer("Desalination creates fresh water for drinking.", refs)
    assert is_just_the_answer("  淡水 ", refs)                   # whitespace stripped
    assert not is_just_the_answer("x", [])                      # no reference: only the empty answer fits
