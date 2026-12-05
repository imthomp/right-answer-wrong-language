import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
from compare_macros import diff_macros  # noqa: E402


def test_diff_macros():
    old = {"A": {"value": "1.0"}, "B": {"value": "2"}, "C": {"value": "x"}}
    new = {"A": {"value": "1.0"}, "B": {"value": "3", "desc": "b"}, "D": {"value": "y"}}
    d = diff_macros(old, new)
    assert d["changed"] == {"B": {"old": "2", "new": "3", "desc": "b"}}
    assert d["added"] == ["D"] and d["removed"] == ["C"]
