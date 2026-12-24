"""Script-aware scoring for lm-evaluation-harness MLQA tasks (drop-in companion to lm_eval/tasks/mlqa).

For an English question over a non-English context, the stock task scores the answer only against the
context-language span, so a correct answer in English scores zero. These tasks keep the stock prompt,
generation settings and native metric, and add:
  f1_sa / exact_match_sa : best of the native score and the score against MLQA's parallel English answer
  contains               : 1 if a normalized reference in either language occurs in the answer, whatever
                           its length or format (content credit; lenient to answers naming several candidates)
  el_cc                  : recommended single score: f1_sa, raised to 1 when the answer's first sentence contains
                           a reference in either language (capped content credit; never below f1_sa)
  english_output         : 1 if the answer is written in English (letters > 80% ASCII)
Parallel answers come from the same-language split of the other language (mlqa.en.en for X->en tasks,
mlqa.X.X for the reverse en<-X tasks, i.e. non-English questions over English contexts), matched by
MLQA's shared question ids.
"""
import re
import string
import unicodedata
from functools import lru_cache

import datasets
from lm_eval.tasks.mlqa.utils import exact_match_score, f1_score


@lru_cache(maxsize=None)
def _answers(lang):
    """Answers of the lang-lang split by question id."""
    out = {}
    for split in ["validation", "test"]:
        for d in datasets.load_dataset("facebook/mlqa", f"mlqa.{lang}.{lang}", split=split):
            out[d["id"]] = d["answers"]["text"]
    return out


def _make_process_docs(alt_lang):
    def process_docs(dataset):
        alt = _answers(alt_lang)

        def _doc(d):
            return {"id": d["id"], "context": d["context"], "question": d["question"],
                    "answers": d["answers"]["text"], "alt_answers": alt.get(d["id"], [])}
        return dataset.map(_doc)
    return process_docs


process_docs = _make_process_docs("en")          # X->en tasks: alternative answer is English
process_docs_ar = _make_process_docs("ar")       # en<-X tasks: alternative answer in the question language
process_docs_zh = _make_process_docs("zh")
process_docs_hi = _make_process_docs("hi")
process_docs_vi = _make_process_docs("vi")
process_docs_de = _make_process_docs("de")
process_docs_es = _make_process_docs("es")


def _cnorm(t):
    t = "".join(c for c in t.lower() if c not in string.punctuation and not unicodedata.category(c).startswith("P"))
    return " " + " ".join(re.sub(r"\b(a|an|the)\b", " ", t).split()) + " "


# Same rule as analysis/content_credit.py (kept identical by tests/test_content_credit.py; this file is loaded
# standalone by lm-evaluation-harness, so it cannot import it): whole-word match in space-delimited scripts,
# substring match for references containing Han, kana or Thai characters.
_UNSEG_CHARS = re.compile(r"[\u0e00-\u0e7f\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")


def _contains(pred, refs):
    p = _cnorm(pred)
    hit = lambda r: bool(r.strip()) and (r.strip() in p if _UNSEG_CHARS.search(r) else r in p)  # noqa: E731
    return float(any(hit(_cnorm(r)) for r in refs))


# First sentence or line; same rule as analysis/harness_robustness.py's _first (kept identical by tests).
_SENT_END = re.compile(r"(?<=[.!?])\s+|(?<=[\u3002\uff01\uff1f\u0964\u061f])\s*|\n")


def _first(pred):
    return _SENT_END.split(pred.strip())[0]


def _is_english(text):
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) / len(letters) > 0.8


def _best(fn, pred, golds, lang):
    return max((fn(pred, g, lang) for g in golds), default=0)


def _results(doc, results, lang, alt_lang="en"):
    """lang: context language (stock scoring); alt_lang: language of the parallel answer."""
    pred = results[0].strip()
    f1 = _best(f1_score, pred, doc["answers"], lang)
    em = _best(exact_match_score, pred, doc["answers"], lang)
    f1_alt = _best(f1_score, pred, doc["alt_answers"], alt_lang)
    em_alt = _best(exact_match_score, pred, doc["alt_answers"], alt_lang)
    return {"f1": f1, "exact_match": em, "f1_sa": max(f1, f1_alt),
            "exact_match_sa": max(float(em), float(em_alt)), "english_output": float(_is_english(pred)),
            "contains": _contains(pred, list(doc["answers"]) + list(doc["alt_answers"])),
            "el_cc": max(max(f1, f1_alt), _contains(_first(pred), list(doc["answers"]) + list(doc["alt_answers"])))}


def process_results_ar(doc, results): return _results(doc, results, "ar")
def process_results_zh(doc, results): return _results(doc, results, "zh")
def process_results_hi(doc, results): return _results(doc, results, "hi")
def process_results_vi(doc, results): return _results(doc, results, "vi")
def process_results_de(doc, results): return _results(doc, results, "de")
def process_results_es(doc, results): return _results(doc, results, "es")


# reverse direction: English context, question (and alternative answer) in another language
def process_results_en_ar(doc, results): return _results(doc, results, "en", "ar")
def process_results_en_zh(doc, results): return _results(doc, results, "en", "zh")
def process_results_en_hi(doc, results): return _results(doc, results, "en", "hi")
def process_results_en_vi(doc, results): return _results(doc, results, "en", "vi")
def process_results_en_de(doc, results): return _results(doc, results, "en", "de")
def process_results_en_es(doc, results): return _results(doc, results, "en", "es")
