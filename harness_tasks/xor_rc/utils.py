"""XOR-TyDi reading comprehension (coastalcph/tydi_xor_rc): native-language question over an English
Wikipedia passage, answer scored against the English span, as in the original task. A correct answer in
the question's language scores zero. Answerable items only. Predictions are logged so they can be
translated to English afterwards (scripts/score_xor_translated.py) for a script-aware score.
"""
from lm_eval.tasks.mlqa.utils import exact_match_score, f1_score


def process_docs(dataset):
    return dataset.filter(lambda d: d["answerable"] and d["answer"]).map(
        lambda d: {"answers": [d["answer"]], "inlang": d["answer_inlang"] or ""})


def _is_english(text):
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) / len(letters) > 0.8


def process_results(doc, results):
    pred = results[0].strip()
    return {"f1": max(f1_score(pred, g, "en") for g in doc["answers"]),
            "exact_match": float(max(exact_match_score(pred, g, "en") for g in doc["answers"])),
            "english_output": float(_is_english(pred))}
