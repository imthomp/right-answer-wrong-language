import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from afriqa_analysis import check_stock  # noqa: E402


def _row(ans, args="P", target="Zambia"):
    return {"arguments": args, "filtered_resps": [ans], "target": target}


def test_different_answers_with_same_prompt_pass_and_are_counted():
    comp = {0: _row("Zambia"), 1: _row("UPND")}
    stock = {0: _row("Zambia"), 1: _row("Lusaka")}
    assert check_stock(comp, stock, stock_f1=0.5) == 50.0


def test_prompt_mismatch_fails():
    with pytest.raises(AssertionError, match="prompt"):
        check_stock({0: _row("x", args="A")}, {0: _row("x", args="B")}, stock_f1=0.0)


def test_metric_mismatch_fails():
    with pytest.raises(AssertionError, match="reproduce"):
        check_stock({0: _row("Zambia")}, {0: _row("Zambia")}, stock_f1=0.3)
