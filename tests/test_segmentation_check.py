import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
pytest.importorskip("jieba")
pytest.importorskip("pythainlp")
from sem2025_gaps import seg, wseg  # noqa: E402


def test_wseg_splits_chinese_into_words_not_characters():
    assert wseg("丹佛野马队").split() == ["丹佛", "野马", "队"]
    assert seg("丹佛").split() == ["丹", "佛"]


def test_wseg_leaves_latin_text_alone():
    assert wseg("Denver Broncos") == "Denver Broncos"


def test_wseg_segments_thai():
    toks = wseg("ทีมเดนเวอร์").split()
    assert len(toks) >= 2 and "".join(toks) == "ทีมเดนเวอร์"
