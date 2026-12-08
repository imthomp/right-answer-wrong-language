import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
from sem2025_backend import compare  # noqa: E402


def _scores(f1):
    return {"theirs": {"f1_has_ans": f1}}


def test_compare_counts_identical_after_strip_and_f1_gap():
    hf = {"en_ar": {"a": " Denver", "b": "1999", "c": "x"}}
    vl = {"en_ar": {"a": "Denver ", "b": "1999", "c": "y"}}
    out = compare(hf, vl, {"en_ar": _scores(50.0)}, {"en_ar": _scores(49.5)})
    assert out["en_ar"]["n"] == 3
    assert out["en_ar"]["identical_pct"] == pytest.approx(200 / 3)
    assert out["en_ar"]["f1_diff"] == pytest.approx(0.5)


def test_compare_rejects_mismatched_items():
    with pytest.raises(AssertionError):
        compare({"en_ar": {"a": "x"}}, {"en_ar": {"b": "x"}}, {"en_ar": _scores(1)}, {"en_ar": _scores(1)})
