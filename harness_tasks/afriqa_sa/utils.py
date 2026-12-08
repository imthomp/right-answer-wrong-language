"""Answer-language-aware scoring for the lm-evaluation-harness AfriQA tasks (drop-in companion to
lm_eval/tasks/afrobench/afriqa, prompt 1).

AfriQA asks a question in an African language about a gold passage in English (French for Fon); the stock task
scores the answer only against the passage-language span (answer_pivot), so a correct answer in the question's
language scores zero. AfriQA also gives each answer in the question's language (answer_lang, written by the
dataset's annotators). These tasks keep the stock prompt, generation and filters, and report per item:
  f1, exact_match      the stock scores: SQuAD F1 against answer_pivot (the stock afriqa utils.f1 normalization),
                       exact match after lower-casing and removing punctuation
  f1_sa, exact_match_sa best of the stock score and the score against answer_lang
  contains             1 if a normalized reference in either language occurs in the answer
  f1_lang              F1 against answer_lang alone
  refs_differ          1 if the two references differ after normalization (only these items can gain credit)
  lang_output          1 if the answer matches answer_lang strictly better than answer_pivot (answer in the
                       question's language; all nine languages use Latin script, so an ASCII test cannot tell)
"""
import re
import string
from collections import Counter


def normalize_answer(s):
    """SQuAD v1.1 normalization, as in lm_eval/tasks/afrobench/afriqa/utils.py."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score(pred, gold):
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    same = sum((Counter(p) & Counter(g)).values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def _em(pred, gold):
    strip = lambda t: "".join(c for c in t.lower() if c not in string.punctuation).strip()  # noqa: E731
    return float(strip(pred) == strip(gold))


def _contains(pred, refs):
    p = " " + normalize_answer(pred) + " "
    return float(any(normalize_answer(r) and " " + normalize_answer(r) + " " in p for r in refs))


def process_results(doc, results):
    pred = results[0].strip()
    pivot, lang = doc["answer_pivot"], doc["answer_lang"]
    f1, f1_lang = f1_score(pred, pivot), f1_score(pred, lang)
    em = _em(pred, pivot)
    return {"f1": f1, "exact_match": em, "f1_sa": max(f1, f1_lang), "exact_match_sa": max(em, _em(pred, lang)),
            "contains": _contains(pred, [pivot, lang]), "f1_lang": f1_lang,
            "refs_differ": float(normalize_answer(pivot) != normalize_answer(lang)),
            "lang_output": float(f1_lang > f1)}
