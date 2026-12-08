"""Standard extractive QA evaluation on XQuAD (no NIAH haystack stuffing).

Tests whether the script-general span extraction skill transfers to vanilla
extractive QA — a separate task from NIAH retrieval. If ar-SFT/zh-SFT adapters
improve direct XQuAD QA (not just NIAH), the skill is task-general, not specific
to the long-context retrieval setting.

Example
-------
python scripts/evaluate_qa_direct.py \
    --model_id meta-llama/Llama-3.1-8B \
    --adapter_path models/llama3.1_finetuned_xling_ar \
    --langs ar zh hi th \
    --n_examples 200 \
    --out metrics/qa_direct_llama_ar_sft.json
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # raww package  # noqa: E401,E702

import os
import json
import random
import argparse

import torch
from tqdm import tqdm

from raww.qa_utils import best_f1, get_model_response, load_model_and_tokenizer
from raww.haystack import load_lang_split


def eval_lang(model, tokenizer, lang, n_examples, rng, max_input_tokens=4096):
    ds = load_lang_split(lang)
    indices = rng.sample(range(len(ds)), min(n_examples, len(ds)))
    scores = []
    for idx in tqdm(indices, desc=lang, leave=False):
        ex = ds[idx]
        context  = ex["context"]
        question = ex["question"]
        answers  = ex["answers"]["text"]
        pred = get_model_response(model, tokenizer, context, question, max_input_tokens)
        scores.append(best_f1(pred, answers))
    return {"lang": lang, "n": len(scores), "avg_f1": sum(scores) / len(scores) if scores else 0.0}


def main(args):
    random.seed(42)
    rng = random.Random(42)
    torch.manual_seed(42)

    model, tokenizer = load_model_and_tokenizer(args.model_id, args.adapter_path)

    results = {}
    for lang in args.langs:
        r = eval_lang(model, tokenizer, lang, args.n_examples, rng)
        results[lang] = r
        print(f"  {lang}: {r['avg_f1']:.1f} F1  (n={r['n']})")

    os.makedirs(os.path.dirname(args.out) if os.path.dirname(args.out) else ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"model_id": args.model_id, "adapter": args.adapter_path,
                   "results": results}, f, indent=2)
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", required=True)
    p.add_argument("--adapter_path", default=None)
    p.add_argument("--langs", nargs="+", default=["ar", "zh", "hi", "th"])
    p.add_argument("--n_examples", type=int, default=200)
    p.add_argument("--out", required=True)
    main(p.parse_args())
