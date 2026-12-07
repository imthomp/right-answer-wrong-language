"""Generate answers for the *SEM 2025 rerun (prompts from build_prompts.py) the way their in_context_learning_model.py
does, with vLLM instead of HF generate: greedy (their k_beams=1), at most 50 new tokens (their max_length), float16
(their torch_dtype), raw prompt text without a chat template, and the prompt truncated to its first 2024 tokens (their
tokenizer call uses truncation=True, max_length=2024 with the default right-side truncation, which can cut the test
question off; we count how often). Seq2seq models (Aya-101) use HF generate with the same settings.

Usage: python generate.py MODEL NAME [--types Regular-Prompt Hint-Prompt] [--pairs en_ar ar_en ...] [--tp 1]
Writes SEM_OUT/preds/NAME/<pair>.<type>.json: {id: raw generated text}, plus truncation counts in _meta.json.
"""
import argparse
import json
import os
from pathlib import Path

SEM_OUT = Path(os.environ.get("SEM_OUT", "/nobackup/autodelete/usr/it238/sem2025_run/out"))
MAX_LEN, MAX_NEW = 2024, 50


def load(pair):
    return [json.loads(line) for line in open(SEM_OUT / "prompts" / f"{pair}.jsonl")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("name")
    ap.add_argument("--types", nargs="+", default=["Regular-Prompt", "Hint-Prompt"])
    ap.add_argument("--pairs", nargs="+", default=None)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--seq2seq", action="store_true")
    ap.add_argument("--causal-hf", action="store_true",
                    help="Use HF causal generate, matching the released runner (validation pilots only)")
    ap.add_argument("--batch-size", type=int, default=8,
                    help="HF generation batch size (ignored by vLLM)")
    ap.add_argument("--limit", type=int, default=None)
    # Their inference uses float16 throughout. vLLM refuses float16 for Gemma-2 (numerical instability), so that model
    # runs in bfloat16; the deviation is recorded in _meta.json.
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    a = ap.parse_args()
    if a.seq2seq and a.causal_hf:
        ap.error("--seq2seq and --causal-hf are mutually exclusive")
    pairs = a.pairs or sorted(p.stem for p in (SEM_OUT / "prompts").glob("*.jsonl"))
    out = SEM_OUT / "preds" / a.name
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "_meta.json"
    meta = json.load(open(meta_path)) if meta_path.exists() else {"model": a.model, "truncated": {}}
    meta["dtype"] = a.dtype
    meta["backend"] = "hf-seq2seq" if a.seq2seq else "hf-causal" if a.causal_hf else "vllm"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    if a.seq2seq or a.causal_hf:
        import torch
        from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM
        model_cls = AutoModelForSeq2SeqLM if a.seq2seq else AutoModelForCausalLM
        model = model_cls.from_pretrained(a.model, torch_dtype=getattr(torch, a.dtype)).to("cuda").eval()
        if a.causal_hf:
            tok.pad_token = tok.eos_token
            tok.padding_side = "left"
    else:
        from vllm import LLM, SamplingParams
        llm = LLM(model=a.model, dtype=a.dtype, tensor_parallel_size=a.tp, max_model_len=MAX_LEN + MAX_NEW,
                  enable_prefix_caching=True, gpu_memory_utilization=0.9, seed=42)
        sp = SamplingParams(temperature=0.0, max_tokens=MAX_NEW)
    for pair in pairs:
        rows = load(pair)[: a.limit]
        for t in a.types:
            f = out / f"{pair}.{t}.json"
            if f.exists():
                continue
            ids = [tok(r["prompts"][t])["input_ids"] for r in rows]
            meta["truncated"][f"{pair}.{t}"] = sum(len(x) > MAX_LEN for x in ids)
            ids = [x[:MAX_LEN] for x in ids]
            if a.seq2seq or a.causal_hf:
                import torch
                texts = []
                for i in range(0, len(ids), a.batch_size):
                    batch = tok.pad({"input_ids": ids[i:i + a.batch_size]}, return_tensors="pt").to(model.device)
                    with torch.no_grad():
                        g = model.generate(**batch, max_new_tokens=MAX_NEW, num_beams=1, do_sample=False,
                                           early_stopping=True)
                    if a.causal_hf:
                        g = g[:, batch["input_ids"].shape[1]:]
                    texts += tok.batch_decode(g, skip_special_tokens=True)
            else:
                res = llm.generate([{"prompt_token_ids": x} for x in ids], sp)
                texts = [r.outputs[0].text for r in res]
            json.dump(dict(zip([r["id"] for r in rows], texts, strict=True)), open(f, "w"), ensure_ascii=False)
            json.dump(meta, open(meta_path, "w"), indent=1)
            print(pair, t, "done; truncated", meta["truncated"][f"{pair}.{t}"], flush=True)


if __name__ == "__main__":
    main()
