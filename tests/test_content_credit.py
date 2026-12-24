"""analysis/content_credit.py: one matching rule for every content-credit number."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from content_credit import contains, contains_padded  # noqa: E402


def test_whole_word_match_in_space_delimited_scripts():
    assert contains("He married Anne Boleyn.", ["Boleyn"]) == 1.0
    assert contains("The kingdom fell.", ["king"]) == 0.0
    assert contains("Это было в Москве.", ["Москве"]) == 1.0


def test_unsegmented_reference_inside_longer_answer():
    """Regression (2026-12-24): space padding rejected Chinese/Thai/Japanese references inside a longer answer."""
    assert contains("博林是英国人", ["博林"]) == 1.0
    assert contains("该公司成立于1998年。", ["1998年"]) == 1.0
    assert contains("เมืองหลวงคือกรุงเทพ", ["กรุงเทพ"]) == 1.0
    assert contains("东京タワーです", ["タワー"]) == 1.0
    assert contains_padded("博林是英国人", ["博林"]) == 0.0


def test_empty_reference_never_matches():
    assert contains("anything", ["", " ", "..."]) == 0.0


def test_all_importers_share_the_rule():
    pytest.importorskip("scipy")   # harness_robustness needs it; offline CI has no scipy
    import harness_robustness
    import xmrc_analysis
    assert harness_robustness.contains is contains and xmrc_analysis.contains is contains


def test_released_harness_task_uses_the_same_rule():
    """Regression (2026-12-24): harness_tasks/mlqa_sa/utils.py kept the old whole-word rule after the fix."""
    import ast
    src = (ROOT / "harness_tasks" / "mlqa_sa" / "utils.py").read_text()
    tree = ast.parse(src)
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in ("_cnorm", "_contains", "_first"))
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in ("_UNSEG_CHARS", "_SENT_END") for t in n.targets))]
    ns = {"re": __import__("re"), "string": __import__("string"), "unicodedata": __import__("unicodedata")}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "mlqa_sa_utils", "exec"), ns)
    cases = [("博林是英国人", ["博林"]), ("该公司成立于1998年。", ["1998年"]), ("เมืองหลวงคือกรุงเทพ", ["กรุงเทพ"]),
             ("The kingdom fell.", ["king"]), ("He married Anne Boleyn.", ["Boleyn"]), ("x", ["", "..."]),
             ("東京タワーです", ["タワー"]), ("It was in the 1990s", ["1990"]), ("Berlin, Germany", ["berlin"])]
    for pred, refs in cases:
        assert ns["_contains"](pred, refs) == contains(pred, refs), (pred, refs)
    if importlib.util.find_spec("scipy") is not None:          # harness_robustness needs scipy (not in CI)
        from harness_robustness import _first
        for t in ["उत्तर पेरिस है। यह", "巴黎。它是", "هل هي باريس؟ نعم", "It is 3.5 km. Then", "a\nb", "no end"]:
            assert ns["_first"](t) == _first(t), t


def test_min_unseg_len_blocks_single_character_substring_matches():
    assert contains("金属导线", ["金"]) == 1.0
    assert contains("金属导线", ["金"], min_unseg_len=2) == 0.0
    assert contains("金属导线", ["金属"], min_unseg_len=2) == 1.0


def test_first_sentence_splits_non_latin_marks():
    """Regression (2026-12-24): the first-sentence cap ignored the Devanagari danda and Arabic question mark."""
    pytest.importorskip("scipy")
    from harness_robustness import _first
    assert _first("उत्तर पेरिस है। यह फ्रांस की राजधानी है।") == "उत्तर पेरिस है।"
    assert _first("巴黎。它是首都。") == "巴黎。"
    assert _first("هل هي باريس؟ نعم") == "هل هي باريس؟"
    assert _first("It is 3.5 km. Then more.") == "It is 3.5 km."
    assert _first("one line\nsecond") == "one line"
