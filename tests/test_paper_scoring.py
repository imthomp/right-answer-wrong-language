"""Tests for the scoring rules the paper's claims rest on.

- harness_tasks/mlqa_sa/utils.py: script-aware (either-language) F1, English-output flag, containment.
- is_english / nat_f1: duplicated across analysis scripts that cannot be imported (module-level data loading);
  the copies are extracted with ast and checked to behave identically.
- latex/macros_v2.{json,tex}: the SSOT macro file and its rendered .tex agree (skipped where latex/ is absent).
"""
import ast
import json
import re
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------ harness task scoring
def _tok_f1(pred, gold, lang=None):
    p, g = re.findall(r"\w+", pred.lower()), re.findall(r"\w+", gold.lower())
    common = len(set(p) & set(g))
    if not common:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 100 * 2 * pr * rc / (pr + rc)


@pytest.fixture
def harness(monkeypatch):
    mlqa_utils = types.SimpleNamespace(f1_score=_tok_f1,
                                       exact_match_score=lambda p, g, lang=None: float(p.strip() == g.strip()))
    for name, mod in {"datasets": types.SimpleNamespace(load_dataset=None), "lm_eval": types.SimpleNamespace(),
                      "lm_eval.tasks": types.SimpleNamespace(), "lm_eval.tasks.mlqa": types.SimpleNamespace(),
                      "lm_eval.tasks.mlqa.utils": mlqa_utils}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.syspath_prepend(str(ROOT / "harness_tasks" / "mlqa_sa"))
    monkeypatch.delitem(sys.modules, "utils", raising=False)
    import utils
    return utils


DOC = {"answers": ["برلين"], "alt_answers": ["Berlin"]}


def test_english_answer_gets_zero_standard_but_full_sa_credit(harness):
    r = harness.process_results_ar(DOC, ["Berlin"])
    assert r["f1"] == 0.0 and r["f1_sa"] == 100.0
    assert r["english_output"] == 1.0 and r["contains"] == 1.0


def test_native_answer_scores_the_same_under_both(harness):
    r = harness.process_results_ar(DOC, ["برلين"])
    assert r["f1"] == r["f1_sa"] == 100.0
    assert r["english_output"] == 0.0


def test_sa_never_lowers_the_score(harness):
    for pred in ["Berlin", "برلين", "Paris", "the city of Berlin", ""]:
        r = harness.process_results_ar(DOC, [pred])
        assert r["f1_sa"] >= r["f1"]
        assert r["exact_match_sa"] >= r["exact_match"]


def test_containment_credits_verbose_answers_that_span_f1_penalizes(harness):
    r = harness.process_results_ar(DOC, ["The answer is Berlin, the capital of Germany."])
    assert r["contains"] == 1.0
    assert 0 < r["f1_sa"] < 50


def test_containment_needs_whole_words(harness):
    assert harness._contains("Berliner Mauer", ["Berlin"]) == 0.0
    assert harness._contains("in Berlin.", ["Berlin"]) == 1.0
    assert harness._contains("anything", [""]) == 0.0


def test_reverse_direction_uses_the_question_language_as_alternative(harness):
    doc = {"answers": ["Berlin"], "alt_answers": ["柏林"]}
    r = harness.process_results_en_zh(doc, ["柏林"])
    assert r["f1"] == 0.0 and r["f1_sa"] == 100.0


# ------------------------------------------------------------------ duplicated helpers
def _extract(path, name):
    tree = ast.parse((ROOT / path).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
    return node, ns[name]


IS_ENGLISH_08 = [("analysis/generate_macros_v2.py", "is_english"), ("analysis/sa_neutrality.py", "is_english"),
                 ("analysis/translate_preds.py", "is_english"), ("scripts/translate_xor_preds.py", "is_english"),
                 ("scripts/reproduce_xmrc.py", "is_english"), ("harness_tasks/mlqa_sa/utils.py", "_is_english")]

CASES = [("Berlin", True), ("برلين", False), ("柏林", False), ("", False), ("1990", False),
         ("Đại Việt", False),
         ("Berlin برلين", False), ("The capital is Berlin (柏林)", True)]


@pytest.mark.parametrize("path,name", IS_ENGLISH_08)
def test_is_english_copies_agree(path, name):
    _, ref = _extract(*IS_ENGLISH_08[0])
    _, fn = _extract(path, name)
    for text, _ in CASES:
        assert fn(text) == ref(text), (path, text)


def test_is_english_rule():
    _, fn = _extract(*IS_ENGLISH_08[0])
    assert fn("Berlin") and fn("The capital is Berlin (柏林)")
    assert not fn("برلين") and not fn("柏林") and not fn("") and not fn("1990")
    assert not fn("Berlin برلين")                      # 6 of 11 letters ASCII
    assert fn("Đại Việt") is False                     # 4 of 7 letters ASCII: below the 80% threshold


def test_gloss_is_english_is_more_lenient_by_design():
    _, gloss = _extract("human_eval/make_glosses.py", "is_english")
    assert gloss("1990") and not gloss("") and not gloss("柏林")


def test_nat_f1_copies_are_identical():
    bodies = {}
    for p in ["analysis/generate_macros_v2.py", "analysis/sa_neutrality.py", "analysis/chance_baseline.py"]:
        node, _ = _extract(p, "nat_f1")
        body = [s for s in node.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
        bodies[p] = ast.dump(ast.Module(body=body, type_ignores=[]))
    assert len(set(bodies.values())) == 1


# ------------------------------------------------------------------ macro SSOT
MACROS_JSON, MACROS_TEX = ROOT / "latex" / "macros_v2.json", ROOT / "latex" / "macros_v2.tex"
needs_latex = pytest.mark.skipif(not MACROS_JSON.exists(), reason="latex/ is private (not in the public repo)")


@needs_latex
def test_macro_tex_is_rendered_from_json():
    js = json.loads(MACROS_JSON.read_text())
    tex = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}$", MACROS_TEX.read_text(), flags=re.M))
    assert tex == {k: v["value"] for k, v in js.items()}


@needs_latex
def test_every_macro_has_source_and_description():
    for name, m in json.loads(MACROS_JSON.read_text()).items():
        assert m.get("source") and m.get("desc"), name


@needs_latex
def test_every_macro_used_in_the_paper_is_defined():
    js = json.loads(MACROS_JSON.read_text())
    main = (ROOT / "latex" / "main.tex").read_text()
    defined = set(re.findall(r"\\(?:re)?newcommand\{?\\(\w+)", main)) | set(js)
    for f in (ROOT / "latex").glob("*.tex"):
        defined |= set(re.findall(r"\\(?:re)?newcommand\{?\\(\w+)", f.read_text()))
    # macro-like names (CamelCase with a known model/metric prefix) used in main.tex must be defined
    used = set(re.findall(r"\\((?:Llama|Gemma|Mistral|Qwen|Syn|Harness|Xmrc|Human)[A-Za-z]+)", main))
    assert not (used - defined), sorted(used - defined)[:20]
