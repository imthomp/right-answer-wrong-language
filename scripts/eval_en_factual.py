"""En-factual needle control experiment (phaseM).

Inserts English-translated XQuAD answer spans into foreign-language haystacks
and evaluates whether en-SFT retrieves them at ceiling (like named_entity/temporal).

If yes: the factual degradation is specifically about the foreign-script span text,
not about question-answer difficulty or content type.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # raww package  # noqa: E401,E702

import os
import sys
import json
import random
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from raww.qa_utils import best_f1, get_model_response, load_model_and_tokenizer
from raww.haystack import generate_haystack, build_factual_item, factual_distractor_pool, load_lang_split
from raww.translate import translate_batch

GRIDS = {
    "coarse": {"lengths": [2000, 4000, 8000], "depths": [0, 50, 100]},
}
PROMPT_HEADROOM = 200


def main(args):
    rng = random.Random(42)
    torch.manual_seed(42)

    model, tokenizer = load_model_and_tokenizer(args.model_id, args.adapter_path)
    tuned = args.adapter_path is not None
    print(f"Model loaded. tuned={tuned}")

    lengths = GRIDS[args.grid]["lengths"]
    depths = GRIDS[args.grid]["depths"]
    results = []

    for lang in args.langs:
        haystack_ds = load_lang_split(lang)
        question_ds = load_lang_split("en")  # questions always in English
        n = min(len(haystack_ds), len(question_ds), 200)

        print(f"\n=== lang={lang}, translating {n} answer spans to English ===")

        # Pre-translate all answer spans from target language to English
        all_items = []
        for idx in range(n):
            needle_text, question, answers = build_factual_item(haystack_ds, question_ds, idx)
            all_items.append((needle_text, question, answers))

        src_answers = [item[0] for item in all_items]
        eng_needles = translate_batch(src_answers, lang, "eng_Latn")
        eng_gold = [translate_batch(item[2], lang, "eng_Latn") for item in all_items]
        print(f"  Translated {len(eng_needles)} answer spans to English.")

        # Build distractor pool from haystack_ds (still foreign-language context as background)
        pool = factual_distractor_pool(haystack_ds)

        for length in lengths:
            for depth in depths:
                cell_scores = []
                idxs = rng.sample(range(n), min(args.n_examples, n))
                for idx in idxs:
                    needle_text = eng_needles[idx]  # English needle
                    question = all_items[idx][1]    # English question
                    answers = eng_gold[idx]          # English gold

                    haystack = generate_haystack(needle_text, pool, length, depth, tokenizer)
                    pred = get_model_response(
                        model, tokenizer, haystack, question,
                        max_input_tokens=length + PROMPT_HEADROOM,
                        use_chat_template=False,
                    )
                    f1_ex = best_f1(pred, answers)
                    cell_scores.append(f1_ex)

                f1 = sum(cell_scores) / len(cell_scores)
                results.append({
                    "model": args.model_id, "tuned": tuned,
                    "lang": lang, "needle_type": "en_factual",
                    "Context Length": length, "Depth (%)": depth, "F1 Score": f1,
                })
                print(f"  lang={lang} L={length:>6} D={depth:>3}%  F1={f1:5.1f}")

    os.makedirs("metrics", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"model_id": args.model_id, "tuned": tuned,
                   "needle_type": "en_factual", "results": results}, f, indent=2)
    print(f"\nSaved {len(results)} rows -> {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", required=True)
    p.add_argument("--adapter_path", default=None)
    p.add_argument("--langs", nargs="+", default=["ar", "zh", "hi", "th"])
    p.add_argument("--grid", choices=list(GRIDS), default="coarse")
    p.add_argument("--n_examples", type=int, default=50)
    p.add_argument("--out", required=True)
    main(p.parse_args())
