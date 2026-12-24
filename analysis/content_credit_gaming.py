"""Can content credit be gamed? Passage-only pseudo-answers on the harness's non-Latin MLQA tasks (ar, zh, hi;
English question, passage in the language), scored like model answers. NOT preregistered (added 2026-12-24).

Pseudo-answers (no model involved):
  passage          the whole passage
  first_sentence   the passage's first sentence
  random_sentence  a passage sentence drawn at random (expected value: mean over the passage's sentences)
Scores: span F1 and EL F1 (lm-evaluation-harness MLQA F1), content credit (reference in the answer, either language),
capped content credit (reference in the answer's first sentence), and the recommended default
max(EL F1, capped content credit). Model answers for comparison: mean over the 33 harness models (two_by_two pool).
Writes metrics/content_credit_gaming.json.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import harness_robustness as hr  # noqa: E402
from content_credit import contains  # noqa: E402

SENT = re.compile(r"(?<=[.!?])\s+|(?<=[\u3002\uff01\uff1f\u0964\u061f])\s*|\n")


def sentences(text):
    return [s for s in SENT.split(text.strip()) if s.strip()]


def scores(pred, doc, lang):
    refs = doc["answers"] + doc["alt_answers"]
    f1 = hr._best_f1(pred, doc["answers"], lang)
    el = max(f1, hr._best_f1(pred, doc["alt_answers"], "en"))
    cx = float(bool(contains(pred, refs)))
    cap = float(bool(contains(hr._first(pred), refs)))
    return {"f1": f1, "el": el, "cx": cx, "cx_capped": cap, "default": max(el, cap)}


def main():
    cfg = hr.configs()
    name = next(n for n, r in cfg.items() if r["kind"] == "base" and hr.load_model(n) is not None)
    out = {"docs_from": name, "baselines": {}, "models": {}}
    acc = {b: {k: [] for k in ["f1", "el", "cx", "cx_capped", "default"]} for b in
           ["passage", "first_sentence", "random_sentence"]}
    for lang in hr.LANGS:
        samples = hr.load_samples(hr.RES / f"mlqa_sa_{name}", f"mlqa_sa_{lang}_en")
        for x in samples:
            doc = x["doc"]
            sents = sentences(doc["context"]) or [doc["context"]]
            for b, preds in [("passage", [doc["context"]]), ("first_sentence", [sents[0]]), ("random_sentence", sents)]:
                per = [scores(p, doc, lang) for p in preds]
                for k in acc[b]:
                    acc[b][k].append(float(np.mean([d[k] for d in per])))
    out["baselines"] = {b: {k: 100 * float(np.mean(v)) for k, v in d.items()} for b, d in acc.items()}
    # model answers, same scores, mean over the harness pool
    names = [n for n, r in cfg.items() if r["chat"] or r["kind"] == "base"]
    per_model = {}
    for n in names:
        d = hr.load_model(n)
        if d is None:
            continue
        vals = {k: [] for k in ["f1", "el", "cx", "cx_capped", "default"]}
        for lang in hr.LANGS:
            s = hr.load_samples(hr.RES / f"mlqa_sa_{n}", f"mlqa_sa_{lang}_en")
            for x in s:
                for k, v in scores(hr.pred_of(x), x["doc"], lang).items():
                    vals[k].append(v)
        per_model[n] = {k: 100 * float(np.mean(v)) for k, v in vals.items()}
    out["models"] = {"n_models": len(per_model),
                     "mean": {k: float(np.mean([m[k] for m in per_model.values()])) for k in ["f1", "el", "cx", "cx_capped", "default"]},
                     "per_model": per_model}
    json.dump(out, open(ROOT / "metrics" / "content_credit_gaming.json", "w"), indent=1)
    for b, v in out["baselines"].items():
        print(b, {k: round(x, 1) for k, x in v.items()})
    print("models", out["models"]["n_models"], {k: round(x, 1) for k, x in out["models"]["mean"].items()})


if __name__ == "__main__":
    main()
