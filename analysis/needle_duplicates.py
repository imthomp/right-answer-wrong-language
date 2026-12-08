"""Flag standard-condition haystacks whose distractors contain a full second copy of the needle.

The standard distractor pool is every XQuAD context in the haystack language, one entry per
question, so it includes the needle paragraph itself. This replays scripts/evaluate.py's seeded sampling
(--seed_per_cell: global `random` seeded per cell, generate_haystack's random.choice loop) with the
Llama-3.1 tokenizer and records, per (lang, length, depth, idx), how many complete needle copies
fall inside the distractor token budget. The replayed example order is checked against the saved
prediction file. Writes metrics/needle_duplicates_llama.json.

Usage: .venv/bin/python analysis/needle_duplicates.py
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # raww package  # noqa: E401,E702
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from transformers import AutoTokenizer  # noqa: E402
from raww.haystack import load_lang_split, factual_distractor_pool  # noqa: E402

LANGS = ["ar", "zh", "hi", "th", "de", "es"]
LENGTHS, DEPTHS, N_EXAMPLES = [2000, 4000, 8000], [0, 50, 100], 50
CHECK = ROOT / "metrics" / "preds_phaseQ_en_sft_standard.json"


def main():
    tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")
    saved = json.load(open(CHECK))
    assert saved["seed_per_cell"] and saved["grid"] == "coarse" and saved["model_id"] == "meta-llama/Llama-3.1-8B"
    cache = {}

    def ids(t):
        if t not in cache:
            cache[t] = tok(t, add_special_tokens=False)["input_ids"]
        return cache[t]

    out = {}
    for lang in LANGS:
        ds = load_lang_split(lang, base=str(ROOT / "data" / "xquad"))
        pool = factual_distractor_pool(ds)
        n = min(len(ds), 200)
        saved_order = [r["idx"] for r in saved["results"] if r["lang"] == lang]
        replay_order = []
        for length in LENGTHS:
            for depth in DEPTHS:
                random.seed(f"{lang}-{length}-{depth}")
                idxs = random.Random(f"idx-{lang}-{length}-{depth}").sample(range(n), min(N_EXAMPLES, n))
                for idx in idxs:
                    needle = ds[idx]["context"]
                    budget = max(0, length - len(ids(needle)))
                    filled, copies = 0, 0
                    while filled < budget:              # same random.choice sequence as generate_haystack
                        d = random.choice(pool)
                        end = filled + len(ids(d))
                        copies += d == needle and end <= budget
                        filled = end
                    out[f"{lang}|{length}|{depth}|{idx}"] = copies
                    replay_order.append(idx)
        assert replay_order == saved_order, f"{lang}: replayed example order differs from {CHECK.name}"
    json.dump(out, open(ROOT / "metrics" / "needle_duplicates_llama.json", "w"), indent=0)
    print("haystacks with a duplicate needle:", sum(v > 0 for v in out.values()), "of", len(out))


if __name__ == "__main__":
    main()
