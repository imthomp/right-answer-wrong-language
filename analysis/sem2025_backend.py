"""Backend and precision check for the rerun of Gorodissky, Sulem & Roth (*SEM 2025). Feeds the SemBackend* macros
(generate_macros_v2.py).

Their runner generates with Hugging Face transformers in float16; our rerun uses vLLM (bfloat16 for Gemma-2, which
vLLM refuses in float16). On the same 300 Regular-prompt items of 7 directions (en_en, en_ar, ar_en, en_zh, zh_en,
en_de, de_en), Mistral-Nemo-Instruct and Gemma-2-9B-it were regenerated with HF float16 (scripts/sem2025/generate.py
--causal-hf) and compared with our vLLM predictions limited to the same ids (preds/<model>_sub300).

Per direction: share of items whose generated text is identical after stripping whitespace, and the absolute
difference in their HasAns F1 (scores/<name>.json, written by scripts/sem2025/rescore.py with their metric).
Inputs: $SEM_ARCHIVE/preds/, $SEM_ARCHIVE/scores/ (private archive; see notes/HANDOFF.md).
Output: metrics/sem2025_backend.json.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARCH = Path(os.environ.get("SEM_ARCHIVE", Path.home() / "nobackup" / "archive" / "raww_sem2025"))
OUT = ROOT / "metrics" / "sem2025_backend.json"
PAIRS = {"mistral_nemo": ("mistral_nemo_hf", "mistral_nemo_sub300"), "gemma2_it": ("gemma2_hf_fp16", "gemma2_9b_it_sub300")}


def compare(hf_preds, vllm_preds, hf_scores, vllm_scores):
    """Per-direction identical-output share (%) and |HasAns F1 difference| for one model."""
    assert set(hf_preds) == set(vllm_preds) == set(hf_scores) == set(vllm_scores), "directions differ"
    out = {}
    for d in sorted(hf_preds):
        a, b = hf_preds[d], vllm_preds[d]
        assert set(a) == set(b) and a, f"item ids differ in {d}"
        same = sum(a[i].strip() == b[i].strip() for i in a)
        out[d] = {"n": len(a), "identical_pct": 100 * same / len(a),
                  "f1_diff": abs(hf_scores[d]["theirs"]["f1_has_ans"] - vllm_scores[d]["theirs"]["f1_has_ans"])}
    return out


def load_preds(name):
    return {f.name.removesuffix(".json"): json.load(open(f))
            for f in sorted((ARCH / "preds" / name).glob("*.json")) if not f.name.startswith("_")}


def main():
    res = {}
    for model, (hf, vl) in PAIRS.items():
        meta = json.load(open(ARCH / "preds" / hf / "_meta.json"))
        assert meta["dtype"] == "float16" and meta["backend"] == "hf-causal", meta
        per = compare(load_preds(hf), load_preds(vl), json.load(open(ARCH / "scores" / f"{hf}.json")),
                      json.load(open(ARCH / "scores" / f"{vl}.json")))
        res[model] = {"per_direction": per, "n_items": per[next(iter(per))]["n"], "n_directions": len(per),
                      "identical_min": min(v["identical_pct"] for v in per.values()),
                      "identical_max": max(v["identical_pct"] for v in per.values()),
                      "f1_diff_max": max(v["f1_diff"] for v in per.values())}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({m: {k: v for k, v in r.items() if k != "per_direction"} for m, r in res.items()}, indent=1),
          file=sys.stderr)


if __name__ == "__main__":
    main()
