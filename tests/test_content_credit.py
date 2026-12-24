"""analysis/content_credit.py: one matching rule for every content-credit number."""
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
