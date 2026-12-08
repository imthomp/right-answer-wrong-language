"""Scoring for harness_tasks/afriqa_sa (no data or model needed)."""
import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "afriqa_sa_utils", Path(__file__).resolve().parents[1] / "harness_tasks" / "afriqa_sa" / "utils.py")
u = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(u)

DOC = {"answer_pivot": "southeastern", "answer_lang": "gabas ta kudu"}


def test_answer_in_question_language_gets_sa_credit_only():
    r = u.process_results(DOC, ["gabas ta kudu"])
    assert r["f1"] == 0 and r["f1_sa"] == 1 and r["exact_match_sa"] == 1
    assert r["lang_output"] == 1 and r["refs_differ"] == 1 and r["contains"] == 1


def test_pivot_answer_keeps_stock_score():
    r = u.process_results(DOC, [" Southeastern. "])
    assert r["f1"] == 1 and r["f1_sa"] == 1 and r["exact_match"] == 1 and r["lang_output"] == 0


def test_identical_references_and_partial_overlap():
    r = u.process_results({"answer_pivot": "Doha", "answer_lang": "Doha"}, ["in Doha city"])
    assert r["refs_differ"] == 0 and r["lang_output"] == 0 and r["contains"] == 1
    assert r["f1"] == pytest.approx(0.5) and r["f1_sa"] == r["f1"]


def test_f1_matches_squad_normalization():
    assert u.f1_score("The Doha", "doha") == 1.0
