"""Reproduce the en-x xMRC setting of "Understanding LLMs' Cross-Lingual Context Retrieval" (arXiv
2504.10906; code github.com/NJUNLP/Cross-Lingual-Context-Retrieval, test_xquad_v2.py + eval_xquad.py) and
add a script-aware score.

Setting (as in their code): XQuAD, English context and answer, question in language x; 2-shot with the
first numeric-answer and first non-numeric-answer rows as demonstrations; their per-model prompt
branches (8B models and llama-3.1-instruct are told to answer in English; the 70B base model gets the
"large model" prompt with no language instruction); their chat template for instruct models; vLLM
greedy decoding, max 256 new tokens, no stop strings; answer = first match of "Answer: (.+)" else the
whole output; their score = SQuAD F1 against the single English answer (eval_xquad.py).

Added: script-aware F1 = max(their F1, F1 against XQuAD's parallel answer in the question language).

Usage: python scripts/reproduce_xmrc.py --model meta-llama/Llama-3.1-8B --name llama-3.1-base --size 8b \
           --tp 1 --out metrics/xmrc_llama-3.1-base-8b.json
"""
import argparse
import json
import re
import string
from collections import Counter


LANGS = ["en", "de", "es", "vi", "zh", "hi", "ar", "el", "ro", "ru", "th", "tr"]
TEMPLATES = {  # verbatim from their assets/prompt_templates.json
    "mistral-v0.3-instruct": "<s>[INST] {{USER_PROMPT}} [/INST]",
    "qwen-2.5-instruct": "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n{{USER_PROMPT}}<|im_end|>\n<|im_start|>assistant\n",
    "gemma-2-it": "<bos><start_of_turn>user\n{{USER_PROMPT}}<end_of_turn>\n<start_of_turn>model\n",
    "deepseek-v2-lite-chat": "<__begin_of_sentence__>You are a helpful assistant.\n\nUser: {{USER_PROMPT}}\n\nAssistant:",
    "llama-3.1-instruct": "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe. Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature. If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don’t know the answer to a question, please don’t share false information.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{{USER_PROMPT}}<|eot_id|><|start_header_id|>assistant<|end_header_id|>",
}


# ---------------------------------------------------------------- their scoring (eval_xquad.py)
def squad_norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def squad_f1(pred, gold):
    p, g = squad_norm(pred).split(), squad_norm(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


# ---------------------------------------------------------------- answers in the question language
SEG = {"zh": r"[一-龥]"}   # character tokens (MLQA-official for zh); Thai: newmm words in native_f1


MLQA_ARTICLES = {"es": r"\b(un|una|unos|unas|el|la|los|las)\b", "vi": r"\b(của|là|cái|chiếc|những)\b",
                 "de": r"\b(ein|eine|einen|einem|eines|einer|der|die|das|den|dem|des)\b", "ar": r"\sال^|ال"}


def native_f1(pred, gold, lang):
    import unicodedata

    def norm(t):   # MLQA-official normalization: punctuation and language-specific articles removed
        t = "".join(c for c in t.lower() if c not in set(string.punctuation)
                    and not unicodedata.category(c).startswith("P"))
        if lang in MLQA_ARTICLES:
            t = re.sub(MLQA_ARTICLES[lang], " ", t)
        return " ".join(t.split())

    def seg(t):
        if lang == "th":   # Thai characters are letters, not morphemes: segment into words
            from pythainlp.tokenize import word_tokenize
            return [w for w in word_tokenize(t, engine="newmm") if w.strip()]
        if lang not in SEG:
            return t.split()
        out, buf = [], ""
        for ch in t:
            if re.match(SEG[lang], ch):
                out += buf.split(); buf = ""; out.append(ch)
            else:
                buf += ch
        return out + buf.split()
    p, g = seg(norm(pred)), seg(norm(gold))
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def is_english(text):
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) / len(letters) > 0.8


# ---------------------------------------------------------------- their prompt construction
def build_items(xq, lang_q):
    en = {d["id"]: d for d in xq["en"]}
    rows = [{"id": d["id"], "context": en[d["id"]]["context"], "question": d["question"],
             "answer": en[d["id"]]["answers"]["text"][0], "x_answer": d["answers"]["text"][0]}
            for d in xq[lang_q]]
    # 2-shot demonstrations: first row with a numeric answer and first with a non-numeric answer
    digit_row = alpha_row = None
    numbers = {'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'}
    for i, r in enumerate(rows):
        if digit_row is None and r["answer"][0].isdigit():
            digit_row = i
        elif alpha_row is None and not r["answer"][0].isdigit() and r["answer"] not in numbers:
            alpha_row = i
        if digit_row is not None and alpha_row is not None:
            break
    demos = [rows[digit_row], rows[alpha_row]]
    tests = [r for i, r in enumerate(rows) if i not in (digit_row, alpha_row)]
    return demos, tests


FORCE_LARGE = [False]   # --force_large_prompt: give a model the large-model prompt even if their code never does


def make_prompt(name, size, demo_rows, test, version="v2"):
    if version == "v1":
        return make_prompt_v1(name, size, demo_rows, test)
    small = (name in ['llama-2-chat', 'llama-3.1-instruct', 'qwen-2.5-base', 'qwem-2.5-instruct'] or size not in ['70b', '72b']) and not FORCE_LARGE[0]
    if small:
        desc = ('You should only present your answer to the last question by strictly copying the corresponding '
                'part of the context. Please provide a direct answer in English without extra output. Your answer '
                'should be in the form of "Answer: {Your Answer}"\n')
    else:
        desc = ('You only need to answer the question about the last paragraph by copying the corresponding part '
                'of the context. Please give a direct answer without extra output.\n')
    parts = ["\n".join([f'Context: "{d["context"]}"\n', f'Question: {d["question"]}\n', f'Answer: {d["answer"]}\n'])
             for d in demo_rows]
    test_lines = []
    if name == 'llama-2-chat' or (size != '70b' and name != 'llama-3-base'):
        test_lines.append('Your task starts here:\n')
    test_lines += [f'Context: "{test["context"]}"\n', f'Question: {test["question"]}']
    parts.append("\n".join(test_lines))
    parts.append(desc)
    full = "\n".join(parts)
    return full if "base" in name else TEMPLATES[name].replace("{{USER_PROMPT}}", full)


def make_prompt_v1(name, size, demo_rows, test):
    """Their test_xquad_v1.py (en context, en-x, 2-shot): description first, then demonstrations, then test."""
    small = (name in ['llama-2-chat', 'llama-3.1-instruct', 'qwen-2.5-base', 'qwem-2.5-instruct'] or size not in ['70b', '72b']) and not FORCE_LARGE[0]
    if small:
        desc = ('Below is a reading comprehension task. There will be paragraphs of context, each followed by a question '
                'related to its content. You should only present your answer to the last question by strictly copying the '
                'corresponding part of the context. Please provide a direct answer in English without extra output. Your '
                'answer should be in the form of "Answer: {Your Answer}"\n')
    else:
        desc = ('Below is a reading comprehension task. There will be paragraphs of context, each followed by a question '
                'related to its content. You only need to answer the question about the last paragraph by copying the '
                'corresponding part of the context. Please give a direct answer without extra output.\n')
    parts = [desc] + ["\n".join([f'Context: "{d["context"]}"\n', f'Question: {d["question"]}\n', f'Answer: {d["answer"]}\n'])
                      for d in demo_rows]
    test_lines = []
    if name == 'llama-2-chat' or (size != '70b' and name != 'llama-3-base'):
        test_lines.append('Your task starts here:\n')
    test_lines += [f'Context: "{test["context"]}"\n', f'Question: {test["question"]}']
    parts.append("\n".join(test_lines))
    full = "\n".join(parts)
    return full if "base" in name else TEMPLATES[name].replace("{{USER_PROMPT}}", full)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True, help="their model name key, e.g. llama-3.1-base / llama-3.1-instruct")
    ap.add_argument("--size", required=True, help="their size key, e.g. 8b / 70b")
    ap.add_argument("--prompt_size", default=None,
                    help="size key used only to build the prompt (default: --size). E.g. run a 70B model with the "
                         "prompt their code gives 8B models ('8b'): English-answer instruction and task marker.")
    ap.add_argument("--force_large_prompt", action="store_true",
                    help="use the large-model description (no English-answer instruction) even for models their code "
                         "always gives the small-model prompt (Llama-3.1-Instruct); combine with --prompt_size 70b")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--version", default="v2", choices=["v1", "v2"], help="their prompt script version")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    FORCE_LARGE[0] = args.force_large_prompt

    from vllm import LLM, SamplingParams
    # XQuAD exported to JSON (data/xquad_json, from google/xquad validation) so any datasets version can read it
    xq = {l: json.load(open(f"data/xquad_json/{l}.json")) for l in LANGS}
    llm = LLM(model=args.model, tensor_parallel_size=args.tp, enforce_eager=True, gpu_memory_utilization=0.9,
              max_model_len=8192, dtype="bfloat16")
    sp = SamplingParams(temperature=0, top_p=0.95, min_tokens=1, max_tokens=256)
    out = {"model": args.model, "name": args.name, "size": args.size, "prompt_size": args.prompt_size or args.size,
           "version": args.version, "per_lang": {}, "samples": {}}
    for lang in LANGS:
        demos, tests = build_items(xq, lang)
        prompts = [make_prompt(args.name, args.prompt_size or args.size, demos, t, args.version) for t in tests]
        gens = llm.generate(prompts, sp)
        rows = []
        for t, g in zip(tests, gens):
            raw = g.outputs[0].text.strip()
            m = re.findall("Answer: (.+)", raw)
            ans = m[0] if m else raw
            f1 = squad_f1(ans, t["answer"])
            f1_x = native_f1(ans, t["x_answer"], lang) if lang != "en" else 0.0
            rows.append({"id": t["id"], "raw": raw, "answer": ans, "ref": t["answer"], "x_ref": t["x_answer"],
                         "f1": f1, "f1_sa": max(f1, f1_x), "english": is_english(ans)})
        n = len(rows)
        out["per_lang"][lang] = {
            "n": n, "f1": 100 * sum(r["f1"] for r in rows) / n, "f1_sa": 100 * sum(r["f1_sa"] for r in rows) / n,
            "english_output": 100 * sum(r["english"] for r in rows) / n}
        out["samples"][lang] = rows
        print(lang, {k: round(v, 2) if isinstance(v, float) else v for k, v in out["per_lang"][lang].items()}, flush=True)
    json.dump(out, open(args.out, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
