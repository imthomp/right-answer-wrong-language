"""analysis/sem2025_gaps.py: per-item scoring and agreement with the rescoring script's helpers."""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import sem2025_gaps as g  # noqa: E402


def _tok_f1(p, gold):
    a, b = p.lower().split(), gold.lower().split()
    common = len(set(a) & set(b))
    return 0.0 if not common else 2 * (common / len(a)) * (common / len(b)) / (common / len(a) + common / len(b))


def _clean(xs):
    return [x["outputs"][0].strip() for x in xs]


def test_english_answer_gets_zero_f1_but_full_sa():
    rows = [{"id": "q1", "gold": "برلين"}]
    s = g.item_scores({"q1": "Berlin"}, rows, {"q1": "Berlin"}, _clean, _tok_f1)[0]
    assert s["f1"] == 0 and s["sa"] == 100 and s["sa_seg"] == 100 and s["english"]


def test_segmentation_gives_partial_credit_to_unsegmented_chinese():
    rows = [{"id": "q1", "gold": "柏林市"}]
    s = g.item_scores({"q1": "柏林"}, rows, {"q1": "Berlin"}, _clean, _tok_f1)[0]
    assert s["f1"] == 0 and s["sa"] == 0 and 0 < s["sa_seg"] < 100 and not s["english"]


def test_empty_answer_is_not_counted_as_english():
    s = g.item_scores({"q1": "  "}, [{"id": "q1", "gold": "x"}], {"q1": "y"}, _clean, _tok_f1)[0]
    assert not s["nonempty"] and not s["english"] and s["sa"] == 0


def test_eq_and_ec_cover_twelve_directions_with_en_en_on_both_sides():
    eq, ec = g.pairs()
    assert len(eq) == len(ec) == 12 and "en_en" in eq and "en_en" in ec
    assert all(p.startswith("en_") for p in eq) and all(p.endswith("_en") for p in ec)


def _fn(path, name):
    tree = ast.parse((ROOT / path).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {"re": __import__("re")}
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "UNSEG" for t in n.targets):
            exec(compile(ast.Module(body=[n], type_ignores=[]), path, "exec"), ns)
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), ns)
    return ns[name]


def test_helpers_match_the_rescoring_script():
    for name in ["is_english", "seg"]:
        a, b = _fn("analysis/sem2025_gaps.py", name), _fn("scripts/sem2025/rescore.py", name)
        for t in ["Berlin", "柏林", "ภาษาไทย", "Berlin 柏林", "", "1990"]:
            assert a(t) == b(t), (name, t)
