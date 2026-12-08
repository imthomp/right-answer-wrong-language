"""MLQA G-XLT evaluation (Lewis et al., 2020): English question, context in another language,
gold = context-language span. Saves per-example predictions plus the parallel English gold
(same MLQA id) so they can be rescored with script-aware F1.

python scripts/evaluate_mlqa.py --model_id meta-llama/Llama-3.1-8B-Instruct --chat --out metrics/mlqa_x.json
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # raww package  # noqa: E401,E702

import argparse
import json
import random

import torch

from raww.qa_utils import best_f1, get_model_response, load_model_and_tokenizer

LANGS = ["ar", "zh", "hi", "vi", "de", "es"]
BASE = "data/mlqa/MLQA_V1/test"


def load_items(lang):
    d = json.load(open(f"{BASE}/test-context-{lang}-question-en.json"))
    return [(q["id"], p["context"], q["question"], [a["text"] for a in q["answers"]])
            for art in d["data"] for p in art["paragraphs"] for q in p["qas"]]


def main(args):
    torch.manual_seed(42)
    en = {i: a for i, _, _, a in load_items("en")}
    model, tokenizer = load_model_and_tokenizer(args.model_id, args.adapter_path, quantize=not args.no_quant)
    rows = []
    for lang in args.langs:
        items = load_items(lang)
        items = random.Random(f"mlqa-{lang}").sample(items, min(args.n, len(items)))
        scores = []
        for qid, ctx, question, answers in items:
            pred = get_model_response(model, tokenizer, ctx, question, max_input_tokens=4096,
                                      use_chat_template=args.chat)
            f1 = best_f1(pred, answers)
            scores.append(f1)
            rows.append({"lang": lang, "id": qid, "pred": pred, "answers": answers,
                         "en_answers": en[qid], "F1 Score": f1})
        print(f"{lang}: n={len(scores)} span F1={sum(scores) / len(scores):.1f}", flush=True)
    json.dump({"model_id": args.model_id, "adapter_path": args.adapter_path, "chat": args.chat,
               "no_quant": args.no_quant, "results": rows},
              open(args.out, "w"), ensure_ascii=False, indent=1)
    print(f"saved {len(rows)} -> {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", required=True)
    p.add_argument("--adapter_path", default=None)
    p.add_argument("--chat", action="store_true")
    p.add_argument("--no_quant", action="store_true")
    p.add_argument("--langs", nargs="+", default=LANGS)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--out", required=True)
    main(p.parse_args())
