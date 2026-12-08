"""Attention-pattern analysis (RQ4b) — needs GPU.

Question: when the model generates its answer, how much attention mass lands on the needle
tokens vs the beginning/end of the context (the lost-in-the-middle signature)? We compare
base vs tuned and (later) monolingual vs cross-lingual on matched (length, depth) cells.

We build the prompt at the *token* level so the needle span is known exactly (decode→re-encode
is not round-trip safe, so post-hoc substring search is unreliable). We then read the
attention from the final position (the model's first generated step attends back over the
context) averaged over heads, and bucket the mass into needle / context-start / context-end /
elsewhere, aggregated per layer.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # raww package  # noqa: E401,E702

import os
import json
import random
import argparse

import torch

from raww.qa_utils import load_model_and_tokenizer, MODEL_CONTEXT_WINDOW
from raww.haystack import load_lang_split, build_factual_item, factual_distractor_pool


def build_prompt_ids(needle_text, distractors, total_tokens, depth_percent, question, tokenizer):
    """Token-level prompt construction. Returns (input_ids[1,T], needle_start, needle_end).

    Mirrors haystack.generate_haystack but tracks the needle span through to the final prompt.
    """
    prefix_ids = tokenizer("Context: ", add_special_tokens=False)["input_ids"]
    suffix_ids = tokenizer(f"\n\nQuestion: {question}\nAnswer:",
                           add_special_tokens=False)["input_ids"]
    needle_ids = tokenizer(needle_text, add_special_tokens=False)["input_ids"]

    noise_budget = max(0, total_tokens - len(needle_ids))
    noise = []
    while len(noise) < noise_budget:
        noise.extend(tokenizer(random.choice(distractors), add_special_tokens=False)["input_ids"])
    noise = noise[:noise_budget]

    insert_idx = int(len(noise) * (depth_percent / 100))
    context_ids = noise[:insert_idx] + needle_ids + noise[insert_idx:]

    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    full = bos + prefix_ids + context_ids + suffix_ids

    needle_start = len(bos) + len(prefix_ids) + insert_idx
    needle_end = needle_start + len(needle_ids)
    return torch.tensor([full]), needle_start, needle_end


def attention_buckets(model, tokenizer, needle_text, distractors, length, depth,
                      question, edge_frac=0.1):
    """Per-layer attention mass (from the final token) on needle vs context edges."""
    input_ids, ns, ne = build_prompt_ids(
        needle_text, distractors, length, depth, question, tokenizer
    )
    input_ids = input_ids.to(model.device)
    with torch.no_grad():
        out = model(input_ids, output_attentions=True, use_cache=False)

    T = input_ids.shape[1]
    edge = max(1, int(T * edge_frac))
    per_layer = []
    for layer_att in out.attentions:           # [1, heads, T, T]
        last = layer_att[0, :, -1, :].mean(0)  # avg over heads -> [T]
        needle = last[ns:ne].sum().item()
        start = last[:edge].sum().item()
        end = last[-edge:].sum().item()
        per_layer.append({"needle": needle, "start": start, "end": end})
    return per_layer, (ne - ns), T


def run(args):
    random.seed(42)
    torch.manual_seed(42)
    window = MODEL_CONTEXT_WINDOW.get(args.model_id, 8192)
    length = min(args.length, window - 200)

    model, tokenizer = load_model_and_tokenizer(
        args.model_id, args.adapter_path, output_attentions=True
    )
    tuned = args.adapter_path is not None

    haystack_ds = load_lang_split(args.lang)
    question_ds = load_lang_split(args.question_lang)
    pool = factual_distractor_pool(haystack_ds)

    records = []
    for depth in args.depths:
        agg = None
        idxs = random.sample(range(min(len(haystack_ds), 200)), args.n_examples)
        for idx in idxs:
            needle_text, question, _ = build_factual_item(haystack_ds, question_ds, idx)
            per_layer, nlen, T = attention_buckets(
                model, tokenizer, needle_text, pool, length, depth, question
            )
            if agg is None:
                agg = [{k: 0.0 for k in d} for d in per_layer]
            for i, d in enumerate(per_layer):
                for k, v in d.items():
                    agg[i][k] += v / args.n_examples
        records.append({"depth": depth, "length": length, "per_layer": agg})
        means = {k: sum(l[k] for l in agg) / len(agg) for k in agg[0]}
        print(f"depth={depth:>3}%  needle={means['needle']:.4f} "
              f"start={means['start']:.4f} end={means['end']:.4f}")

    os.makedirs("metrics", exist_ok=True)
    safe = args.model_id.split("/")[-1]
    suffix = "tuned" if tuned else "base"
    out = f"metrics/{safe}_{suffix}_{args.lang}_attention.json"
    with open(out, "w") as f:
        json.dump({"model_id": args.model_id, "tuned": tuned, "lang": args.lang,
                   "question_lang": args.question_lang, "records": records}, f, indent=2)
    print(f"\nSaved -> {out}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", required=True)
    p.add_argument("--adapter_path", default=None)
    p.add_argument("--lang", default="en")
    p.add_argument("--question_lang", default="en")
    p.add_argument("--length", type=int, default=4000)
    p.add_argument("--depths", nargs="+", type=int, default=[0, 25, 50, 75, 100])
    p.add_argument("--n_examples", type=int, default=10)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
