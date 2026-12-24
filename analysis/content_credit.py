"""Content credit: a normalized reference occurs in the answer (insensitive to answer length and format).

Shared by analysis/xmrc_analysis.py and analysis/harness_robustness.py (and, through them, every content-credit
number in the paper).

Matching rule. Text is lower-cased, punctuation is dropped, English articles are removed, and whitespace is
collapsed. A reference in a space-delimited script must occur as whole words (padded with spaces on both sides,
so "king" does not match "kingdom"). A reference containing Han, kana or Thai characters, scripts written without
spaces between words, is matched as a plain substring: the padded rule would otherwise reject 博林 inside
博林是英国人 (fixed 2026-12-24; regression test in tests/test_content_credit.py).
"""
import re
import string
import unicodedata

UNSEG_CHARS = re.compile(r"[\u0e00-\u0e7f\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")


def _cnorm(t):
    t = "".join(c for c in t.lower() if c not in string.punctuation and not unicodedata.category(c).startswith("P"))
    return " " + " ".join(re.sub(r"\b(a|an|the)\b", " ", t).split()) + " "


def _hit(ref, p, min_unseg_len=1):
    r = _cnorm(ref)
    if not r.strip():
        return False
    if UNSEG_CHARS.search(r) and len(r.strip()) >= min_unseg_len:
        return r.strip() in p
    return r in p


def contains(pred, refs, min_unseg_len=1):
    """1.0 if any reference in `refs` occurs in `pred` under the matching rule above, else 0.0.
    min_unseg_len (sensitivity check only): unsegmented-script references shorter than this fall back to
    whole-word matching, so a one-character reference cannot match inside an unrelated word."""
    p = _cnorm(pred)
    return float(any(_hit(r, p, min_unseg_len) for r in refs))


def contains_padded(pred, refs):
    """The rule before the 2026-12-24 fix (whole-word match in every script). Kept only so the preregistered
    human-evaluation analysis can be reproduced exactly as registered; do not use for new numbers."""
    p = _cnorm(pred)
    return float(any(_cnorm(r).strip() and _cnorm(r) in p for r in refs))
