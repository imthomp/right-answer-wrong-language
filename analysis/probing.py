"""Cross-lingual representational similarity analysis.

For each (model condition × layer), extracts hidden-state vectors at answer-span
token positions from matched XQuAD examples (same idx → same semantic content,
different scripts), then computes mean cosine similarity between language pairs.

Key question: do ar-SFT / zh-SFT adapters push representations of answer spans
toward a shared cross-lingual subspace that en-SFT does not?
If CosSim(ar, zh) and CosSim(ar, hi) increase after ar-SFT but not after en-SFT,
the adapter is teaching a language-agnostic extraction procedure.

Outputs:
  metrics/probing_{label}.json  — per-layer cosine similarity for each language pair
  figures/fig9_probing.png      — line chart: layer vs CosSim, one subplot per pair

Usage
-----
# Base model
python analysis/probing.py --model_id meta-llama/Llama-3.1-8B --label base

# English SFT
python analysis/probing.py --model_id meta-llama/Llama-3.1-8B \
    --adapter_path models/llama3.1_finetuned --label en_sft

# Arabic SFT
python analysis/probing.py --model_id meta-llama/Llama-3.1-8B \
    --adapter_path models/llama3.1_finetuned_xling_ar --label ar_sft
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # raww package  # noqa: E401,E702

import os
import sys
import json
import random
import argparse
from itertools import combinations

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys_path_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, sys_path_dir)
from raww.qa_utils import load_model_and_tokenizer
from raww.haystack import load_lang_split

LANGS = ["ar", "zh", "hi", "th"]
PAIRS = list(combinations(LANGS, 2))

# Validated palette for language pairs (up to 6 pairs from 4 languages)
PAIR_COLORS = {
    ("ar", "zh"): "#eda100",
    ("ar", "hi"): "#2a78d6",
    ("ar", "th"): "#1baf7a",
    ("zh", "hi"): "#e34948",
    ("zh", "th"): "#4a3aa7",
    ("hi", "th"): "#e87ba4",
}


def extract_span_representations(model, tokenizer, ds_by_lang, indices, device, max_tokens=2048):
    """Return {lang: tensor[n_examples, n_layers, hidden_size]} at answer-span positions."""
    all_reps = {lang: [] for lang in ds_by_lang}

    for idx in indices:
        for lang, ds in ds_by_lang.items():
            ex = ds[idx]
            context      = ex["context"]
            question     = ex["question"]
            answer_start = ex["answers"]["answer_start"][0]
            answer_text  = ex["answers"]["text"][0]

            prompt = f"Context: {context}\n\nQuestion: {question}\nAnswer:"
            enc = tokenizer(prompt, return_tensors="pt", truncation=True,
                            max_length=max_tokens, return_offsets_mapping=True)

            # Find which tokens overlap with the answer span in the context.
            # The answer sits at answer_start in context, which is offset by
            # len("Context: ") = 9 characters in the prompt.
            ctx_offset    = len("Context: ")
            span_start    = ctx_offset + answer_start
            span_end      = span_start + len(answer_text)
            offsets       = enc["offset_mapping"][0]  # [T, 2]
            span_mask     = torch.zeros(offsets.shape[0], dtype=torch.bool)
            for i, (s, e) in enumerate(offsets.tolist()):
                if s < span_end and e > span_start and e > s:
                    span_mask[i] = True

            if not span_mask.any():
                # Fall back to last-quarter tokens if span not found
                T = offsets.shape[0]
                span_mask[max(0, 3 * T // 4):] = True

            input_ids = enc["input_ids"].to(device)
            with torch.no_grad():
                out = model(input_ids, output_hidden_states=True, use_cache=False)

            # out.hidden_states: tuple of [1, T, H], length = n_layers + 1
            span_vecs = []
            for layer_hs in out.hidden_states[1:]:          # skip embedding layer
                hs = layer_hs[0]                            # [T, H]
                vec = hs[span_mask].mean(0).cpu().float()   # [H]
                span_vecs.append(vec)
            all_reps[lang].append(torch.stack(span_vecs))  # [n_layers, H]

    # Stack to [n_examples, n_layers, H]
    return {lang: torch.stack(vecs) for lang, vecs in all_reps.items() if vecs}


def cosine_similarity_matrix(a, b):
    """Mean cosine similarity between matched rows of a and b. [n, H] each."""
    a_n = torch.nn.functional.normalize(a, dim=-1)
    b_n = torch.nn.functional.normalize(b, dim=-1)
    return (a_n * b_n).sum(-1).mean().item()


def run(args):
    random.seed(42)
    torch.manual_seed(42)

    model, tokenizer = load_model_and_tokenizer(
        args.model_id, args.adapter_path, output_attentions=False
    )
    device = next(model.parameters()).device

    ds_by_lang = {lang: load_lang_split(lang) for lang in LANGS}
    n = min(args.n_examples, min(len(ds) for ds in ds_by_lang.values()))
    indices = random.sample(range(n), n)

    print(f"Extracting representations for {n} examples × {len(LANGS)} languages ...")
    reps = extract_span_representations(model, tokenizer, ds_by_lang, indices, device,
                                        max_tokens=args.max_tokens)

    n_layers = next(iter(reps.values())).shape[1]
    results = {}
    for lang_a, lang_b in PAIRS:
        if lang_a not in reps or lang_b not in reps:
            continue
        per_layer = []
        for layer in range(n_layers):
            a = reps[lang_a][:, layer, :]   # [n, H]
            b = reps[lang_b][:, layer, :]
            per_layer.append(cosine_similarity_matrix(a, b))
        key = f"{lang_a}-{lang_b}"
        results[key] = per_layer
        print(f"  {key}: mean={np.mean(per_layer):.4f}  "
              f"peak={max(per_layer):.4f} @ layer {per_layer.index(max(per_layer))}")

    os.makedirs("metrics", exist_ok=True)
    out_json = f"metrics/probing_{args.label}.json"
    with open(out_json, "w") as f:
        json.dump({"model_id": args.model_id, "adapter": args.adapter_path,
                   "label": args.label, "n_layers": n_layers, "n_examples": n,
                   "results": results}, f, indent=2)
    print(f"Saved -> {out_json}")

    _plot(results, n_layers, args.label)


def _plot(results, n_layers, label):
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 5.0), dpi=200, sharey=True)
    axes = axes.flatten()
    layers = list(range(n_layers))

    for ax, (lang_a, lang_b) in zip(axes, PAIRS):
        key = f"{lang_a}-{lang_b}"
        if key not in results:
            ax.set_visible(False)
            continue
        color = PAIR_COLORS.get((lang_a, lang_b), "#555555")
        ax.plot(layers, results[key], color=color, linewidth=1.8)
        ax.set_title(f"{lang_a} ↔ {lang_b}", fontsize=9)
        ax.set_xlabel("Layer", fontsize=8)
        ax.set_ylabel("Mean CosSim", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"Cross-lingual answer-span similarity — {label}", fontsize=10)
    fig.tight_layout()
    os.makedirs("figures", exist_ok=True)
    out_fig = f"figures/fig9_probing_{label}.png"
    fig.savefig(out_fig, bbox_inches="tight")
    print(f"Saved -> {out_fig}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", required=True)
    p.add_argument("--adapter_path", default=None)
    p.add_argument("--label", required=True,
                   help="Short tag for output filenames, e.g. base / en_sft / ar_sft")
    p.add_argument("--n_examples", type=int, default=50)
    p.add_argument("--max_tokens",  type=int, default=2048)
    run(p.parse_args())
