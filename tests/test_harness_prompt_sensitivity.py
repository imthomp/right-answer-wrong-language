import sys
from pathlib import Path

import pytest

pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from harness_prompt_sensitivity import summarize  # noqa: E402


def test_identical_variant_matches_stock():
    f1, sa = [10, 20, 30, 40], [15, 18, 45, 41]
    r = summarize(f1, sa, f1, sa)
    assert r["tau_f1_vs_stock"] == 1.0 and r["tau_sa_vs_stock"] == 1.0 and r["moved_f1_vs_stock"] == 0
    assert abs(r["mean_gain"] - 4.75) < 1e-9


def test_reordering_within_variant():
    r = summarize([1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4], [4, 3, 2, 1])
    assert r["tau_f1_sa"] == -1.0
