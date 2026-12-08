"""NIAH with contamination-free needles (data/synthetic_needles.json from analysis/make_synthetic_needles.py).

Same protocol as scripts/evaluate.py's seeded factual condition: the needle (an invented-fact passage in the haystack
language) is inserted into same-language XQuAD distractor paragraphs filling the length budget at the given
depth, the question is in English, and the model's answer is generated greedily (qa_utils.get_model_response).
Writes per-example predictions with both references; scoring is in analysis/generate_macros_v2.py.

Usage: python scripts/evaluate_synthetic.py --model_id meta-llama/Llama-3.1-8B [--adapter_path ...] [--chat]
       [--needle_absent] --out metrics/preds_synth_<name>.json
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # raww package  # noqa: E401,E702
import argparse
import json
import random
from pathlib import Path

from raww.haystack import generate_haystack, load_lang_split, factual_distractor_pool
from raww.qa_utils import get_model_response, load_model_and_tokenizer

ROOT = Path(__file__).resolve().parent.parent
LANGS = ["ar", "zh", "hi", "th", "de", "es"]
LENGTHS, DEPTHS = [2000, 4000, 8000], [0, 50, 100]
PROMPT_HEADROOM = 200


def main(args):
    facts = json.load(open(ROOT / "data" / "synthetic_needles.json"))
    model, tok = load_model_and_tokenizer(args.model_id, adapter_path=args.adapter_path)
    lengths = [L for L in LENGTHS if L <= args.max_length]
    rows = []
    for lang in LANGS:
        pool = factual_distractor_pool(load_lang_split(lang))
        for length in lengths:
            for depth in DEPTHS:
                random.seed(f"synth-{lang}-{length}-{depth}")
                picks = random.Random(f"synth-idx-{lang}-{length}-{depth}").sample(range(len(facts)), min(args.n_examples, len(facts)))
                for k in picks:
                    f = facts[k]
                    if args.needle_absent:   # distractors only; drop nothing (invented facts appear nowhere else)
                        hay = generate_haystack("", pool, length, depth, tok)
                    else:
                        hay = generate_haystack(f["passage"][lang], pool, length, depth, tok)
                    pred = get_model_response(model, tok, hay, f["question"], max_input_tokens=length + PROMPT_HEADROOM,
                                              use_chat_template=args.chat)
                    rows.append({"lang": lang, "id": f["id"], "type": f["type"], "Context Length": length,
                                 "Depth (%)": depth, "pred": pred, "answer": f["answer"][lang], "answer_en": f["answer_en"]})
            print(lang, "done", flush=True)
    json.dump({"model_id": args.model_id, "adapter": args.adapter_path, "chat": args.chat,
               "needle_absent": args.needle_absent, "results": rows}, open(args.out, "w"), ensure_ascii=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", required=True)
    p.add_argument("--adapter_path", default=None)
    p.add_argument("--chat", action="store_true")
    p.add_argument("--needle_absent", action="store_true")
    p.add_argument("--n_examples", type=int, default=50)
    p.add_argument("--max_length", type=int, default=8000)
    p.add_argument("--out", required=True)
    main(p.parse_args())
