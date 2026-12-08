"""Counterfactual-needle control: does the model read the needle or recall memorized SQuAD answers?

XQuAD is translated SQuAD, so a correct (English) answer could come from parametric memory cued by
the passage topic rather than from reading the non-English needle. Here the numeric answer in the
needle is changed (e.g. 1990 -> 1996) everywhere in that paragraph, and every paragraph that still
contains the original number is removed from the distractor pool. Reading predicts the new number,
memory predicts the original. Digits are script-independent, so no translation of altered answers
is needed.

Items: XQuAD items whose answer contains digits, with the same digit runs in all seven languages
(179 of 1190 in the runs reported; 171 after also skipping runs with a leading zero, as
thousands-separated numbers like "70,000" cannot keep their digit count). Each item is run twice with the same seed, original and counterfactual needle, so
haystacks differ only in the swapped digits.

Example
-------
python scripts/evaluate_counterfactual.py --model_id meta-llama/Llama-3.1-8B \
    --adapter_path models/llama3.1_finetuned --out metrics/preds_cf_en_sft.json
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # raww package  # noqa: E401,E702

import argparse
import json
import random
import re

import torch

from raww.haystack import generate_haystack, load_lang_split
from raww.qa_utils import get_model_response, load_model_and_tokenizer

LANGS = ["ar", "zh", "hi", "th", "de", "es"]
PROMPT_HEADROOM = 200
EASTERN = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹०१२३४५६७८९๐๑๒๓๔๕๖๗๘๙", "0123456789" * 4)


def digit_runs(s):
    return re.findall(r"\d+", s.translate(EASTERN))


def new_value(v, rng):
    """A different number with the same digit count (years move by a few years)."""
    s = str(v)
    lo, hi = (0, 9) if len(s) == 1 else (10 ** (len(s) - 1), 10 ** len(s) - 1)
    if len(s) == 4 and 1000 <= v <= 2100:
        cands = [v + d for d in list(range(-9, -2)) + list(range(3, 10))]
    elif v < 10:
        cands = [x for x in range(1, 10) if x != v]
    else:
        spread = max(3, v // 4)
        cands = [v + d for d in list(range(-spread, -2)) + list(range(3, spread + 1))]
    cands = [c for c in cands if lo <= c <= hi and c != v]
    return rng.choice(cands)


def sub_number(text, old, new):
    return re.sub(rf"(?<!\d){re.escape(old)}(?!\d)", new, text)


def build_items(data):
    """Items with identical answer digit runs in every language, and the counterfactual mapping."""
    items = []
    for i in range(len(data["en"])):
        runs = digit_runs(data["en"][i]["answers"]["text"][0])
        if not runs:
            continue
        if any(digit_runs(data[l][i]["answers"]["text"][0]) != runs for l in LANGS):
            continue
        if any(r in digit_runs(data["en"][i]["question"]) for r in runs):
            continue                                    # question gives the number away
        if any(len(r) > 1 and r.startswith("0") for r in runs):
            continue                                    # e.g. the "000" of "70,000": cannot keep its digit count
        rng = random.Random(f"cf-{i}")
        mapping = {}
        for r in dict.fromkeys(runs):
            for _ in range(20):
                n = str(new_value(int(r), rng))
                if n not in runs and n not in mapping.values() and all(
                        n not in digit_runs(data[l][i]["context"]) for l in LANGS + ["en"]):
                    mapping[r] = n
                    break
        if len(mapping) != len(set(runs)):
            continue
        # the original number must actually occur in every needle (it is an extractive answer)
        if any(not re.search(rf"(?<!\d){re.escape(r)}(?!\d)", data[l][i]["context"])
               for l in LANGS for r in mapping):
            continue
        items.append({"idx": i, "mapping": mapping, "orig": runs, "new": [mapping[r] for r in runs]})
    return items


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", required=True)
    p.add_argument("--adapter_path", default=None)
    p.add_argument("--length", type=int, default=2000)
    p.add_argument("--depths", type=int, nargs="+", default=[0, 50, 100])
    p.add_argument("--max_items", type=int, default=None, help="for smoke tests")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    torch.manual_seed(42)
    data = {l: load_lang_split(l) for l in LANGS + ["en"]}
    items = build_items(data)[: args.max_items]
    print(f"{len(items)} counterfactual items")
    model, tokenizer = load_model_and_tokenizer(args.model_id, args.adapter_path)

    rows = []
    for lang in LANGS:
        ds = data[lang]
        contexts = ds["context"]
        for it in items:
            i, mapping = it["idx"], it["mapping"]
            needle = ds[i]["context"]
            cf_needle = needle
            for old, new in mapping.items():
                cf_needle = sub_number(cf_needle, old, new)
            # distractors: drop the needle paragraph and any paragraph mentioning an original number
            pool = [c for c in contexts if c != needle and not any(
                re.search(rf"(?<!\d){re.escape(o)}(?!\d)", c.translate(EASTERN)) for o in mapping)]
            question = data["en"][i]["question"]
            for depth in args.depths:
                for cond, text in [("original", needle), ("counterfactual", cf_needle)]:
                    random.seed(f"cf-{lang}-{i}-{depth}")       # identical distractors for both conditions
                    haystack = generate_haystack(text, pool, args.length, depth, tokenizer)
                    pred = get_model_response(model, tokenizer, haystack, question,
                                              max_input_tokens=args.length + PROMPT_HEADROOM)
                    rows.append({"lang": lang, "idx": i, "depth": depth, "cond": cond, "pred": pred,
                                 "orig": it["orig"], "new": it["new"],
                                 "answer": ds[i]["answers"]["text"][0],
                                 "en_answer": data["en"][i]["answers"]["text"][0]})
        print(f"  {lang} done ({len(rows)} rows)")

    with open(args.out, "w") as f:
        json.dump({"model_id": args.model_id, "adapter_path": args.adapter_path, "length": args.length,
                   "depths": args.depths, "n_items": len(items), "results": rows}, f, indent=1)
    print(f"Saved {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
