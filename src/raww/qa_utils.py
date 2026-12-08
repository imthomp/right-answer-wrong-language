"""Shared QA scoring + model-loading utilities (extracted from scripts/run_model.py)."""

import re
import string
from collections import Counter

import os
from pathlib import Path

def _resolve_local(model_id):
    """Return the local snapshot directory for model_id, falling back to model_id.

    When a directory path is passed to from_pretrained, transformers sets _is_local=True
    and skips the is_base_mistral() network call that breaks HF_HUB_OFFLINE mode in
    newer transformers versions.
    """
    p = Path(model_id)
    if p.is_dir():
        return str(p)
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    snaps = hub / ("models--" + model_id.replace("/", "--")) / "snapshots"
    if snaps.is_dir():
        candidates = sorted(snaps.iterdir())
        if candidates:
            return str(candidates[-1])
    return model_id  # fallback: let transformers handle it


# --------------------------------------------------------------------------- #
# SQuAD-style scoring (verbatim from scripts/run_model.py)
# --------------------------------------------------------------------------- #
def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        return "".join(ch for ch in text if ch not in set(string.punctuation))

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def f1_score(prediction, ground_truth):
    pred_tokens = normalize_answer(prediction).split()
    truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(pred_tokens) & Counter(truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(pred_tokens)
    recall = 1.0 * num_same / len(truth_tokens)
    return (2 * precision * recall) / (precision + recall) * 100


def best_f1(prediction, answers):
    """Max F1 over a list of acceptable answer strings."""
    return max(f1_score(prediction, a) for a in answers) if answers else 0


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
def _build_prompt(tokenizer, context, query, use_chat_template, instruction=None):
    if use_chat_template and getattr(tokenizer, "chat_template", None):
        system = "Answer questions based on the provided context. Give only the exact answer phrase, nothing else."
        if instruction:
            system = f"{system} {instruction}"
        user = f"Context: {context}\n\nQuestion: {query}"
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            # enable_thinking=False turns off Qwen3 reasoning; other templates ignore it
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False)
        except Exception:
            # some templates (Gemma) reject a system role: fold it into the user turn
            messages = [{"role": "user", "content": f"{system}\n\n{user}"}]
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False)
    prefix = f"{instruction}\n\n" if instruction else ""
    return f"{prefix}Context: {context}\n\nQuestion: {query}\nAnswer:"


def get_model_response(model, tokenizer, context, query, max_input_tokens,
                       use_chat_template=False, instruction=None):
    import torch

    prompt = _build_prompt(tokenizer, context, query, use_chat_template, instruction)
    # chat templates already include the BOS token; don't add a second one
    inputs = tokenizer(
        prompt, return_tensors="pt", truncation=True, max_length=max_input_tokens,
        add_special_tokens=not use_chat_template,
    ).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=50,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = outputs[0, inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    return text.split("\n")[0].strip()


# --------------------------------------------------------------------------- #
# Model / tokenizer loading
# --------------------------------------------------------------------------- #
# Real context windows; the original code hard-capped these at 2048/8192 which would
# defeat a fine length grid. Used to truncate the grid per model.
MODEL_CONTEXT_WINDOW = {
    "meta-llama/Llama-3.1-8B": 131072,
    "meta-llama/Llama-3.1-8B-Instruct": 131072,
    "google/gemma-7b": 8192,
    "mistralai/Mistral-7B-v0.1": 32768,
    "CohereForAI/aya-expanse-8b": 8192,
    "Qwen/Qwen2.5-32B-Instruct": 32768,
    "Qwen/Qwen2.5-7B-Instruct": 32768,
    "Qwen/Qwen3-8B": 32768,
    "google/gemma-2-9b-it": 8192,
    "mistralai/Mistral-7B-Instruct-v0.3": 32768,
    "meta-llama/Meta-Llama-3-70B": 8192,
}


def load_model_and_tokenizer(model_id, adapter_path=None, output_attentions=False, quantize=True):
    """4-bit (default) or bf16 load of base model (+ optional LoRA adapter). Returns (model, tokenizer)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    # Resolve to local snapshot dir so _is_local=True, bypassing the is_base_mistral()
    # network call introduced in newer transformers (breaks HF_HUB_OFFLINE on compute nodes).
    local_path = _resolve_local(model_id)
    tokenizer = AutoTokenizer.from_pretrained(
        local_path, trust_remote_code=True, local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        local_path,
        quantization_config=bnb_config if quantize else None,
        dtype=None if quantize else torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True,
        attn_implementation="eager" if output_attentions else None,
    )
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer
