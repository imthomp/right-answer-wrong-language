"""Rescore saved factual-needle predictions against native-script gold OR the parallel
XQuAD-en gold, to separate "answered in English" from "failed to find the answer".

Usage: python analysis/rescore_output_language.py metrics/preds_phaseP_*.json
Writes metrics/phaseP_rescore.json.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # raww package  # noqa: E401,E702

import sys
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from datasets import load_from_disk

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from raww.qa_utils import best_f1

EN = load_from_disk("data/xquad/en")
_answer_to_idx = {}


def en_golds(lang, row):
    if "idx" in row:
        idxs = [row["idx"]]
    else:
        if lang not in _answer_to_idx:
            m = defaultdict(list)
            for i, a in enumerate(load_from_disk(f"data/xquad/{lang}")["answers"][:200]):
                m[a["text"][0]].append(i)
            _answer_to_idx[lang] = m
        idxs = _answer_to_idx[lang][row["answer"]]
    return [t for i in idxs for t in EN[i]["answers"]["text"]]


def latin_share(s):
    letters = [c for c in s if c.isalpha()]
    return sum(c.isascii() for c in letters) / len(letters) if letters else 0.0


def rescore(path):
    rows = json.load(open(path))["results"]
    out = {}
    for lang in sorted({r["lang"] for r in rows}):
        rs = [r for r in rows if r["lang"] == lang and "pred" in r]
        native = np.array([r["F1 Score"] for r in rs])
        lenient = np.array([max(r["F1 Score"], best_f1(r["pred"], en_golds(lang, r))) for r in rs])
        latin_out = np.array([latin_share(r["pred"]) > 0.8 for r in rs])
        out[lang] = {
            "n": len(rs),
            "native_f1": float(native.mean()),
            "lenient_f1": float(lenient.mean()),
            "latin_output_frac": float(latin_out.mean()),
        }
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    out_path = "metrics/phaseP_rescore.json"
    if "--out" in args:
        i = args.index("--out")
        out_path = args[i + 1]
        args = args[:i] + args[i + 2:]
    results = {Path(p).stem: rescore(p) for p in args}
    for name, by_lang in results.items():
        print(name)
        for lang, s in by_lang.items():
            print(f"  {lang}: n={s['n']:4d}  native={s['native_f1']:5.1f}  "
                  f"lenient={s['lenient_f1']:5.1f}  latin-output={s['latin_output_frac']:.0%}")
    Path(out_path).write_text(json.dumps(results, indent=2))
