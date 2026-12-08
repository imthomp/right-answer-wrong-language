import pytest

from raww.qa_utils import best_f1, f1_score, normalize_answer


def test_normalize_answer_matches_squad_conventions():
    assert normalize_answer("The Denver-Broncos!") == "denverbroncos"


def test_f1_credits_partial_overlap():
    assert f1_score("Denver Broncos", "the Denver Broncos") == 100.0
    assert f1_score("Denver", "Denver Broncos") == pytest.approx(200 / 3)


def test_best_f1_uses_best_acceptable_answer():
    assert best_f1("Broncos", ["Denver Broncos", "Broncos"]) == 100.0
    assert best_f1("anything", []) == 0
