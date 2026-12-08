"""LLM-judge reference labels for comparing answer-scoring methods.

Draws a seeded, stratified sample of predictions (NIAH and MLQA; several models; every language)
and asks Qwen2.5-32B-Instruct whether each prediction gives the same answer as the reference,
in either language. Writes metrics/judge_sample.json (items + YES/NO labels) and
notes/human_check.csv (100 items, judge label hidden) for human validation of the judge.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # raww package  # noqa: E401,E702

import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from datasets import load_from_disk  # noqa: E402

M = ROOT / "metrics"
NAME = {"ar": "Arabic", "zh": "Chinese", "hi": "Hindi", "th": "Thai", "de": "German",
        "es": "Spanish", "vi": "Vietnamese"}
PER_CELL = 40
XQ_EN = load_from_disk(str(ROOT / "data/xquad/en"))
XQ = {l: load_from_disk(str(ROOT / f"data/xquad/{l}")) for l in ["ar", "zh", "hi", "th", "de", "es"]}

NIAH = ["preds_phaseQ_base_standard.json", "preds_phaseQ_en_sft_standard.json",
        "preds_phaseS_llama_ar_sft.json", "preds_phaseU_llama_inst_standard.json",
        "preds_phaseU_qwen3_standard.json", "preds_phaseU_gemma2_inst_standard.json"]
MLQA = ["mlqa_llama_en_sft.json", "mlqa_llama_inst.json", "mlqa_qwen25_inst.json",
        "mlqa_gemma2_inst.json"]


def mlqa_questions(lang):
    d = json.load(open(ROOT / f"data/mlqa/MLQA_V1/test/test-context-{lang}-question-en.json"))
    return {q["id"]: q["question"] for a in d["data"] for p in a["paragraphs"] for q in p["qas"]}


def build_sample():
    items, rng = [], random.Random(0)
    for f in NIAH:
        rows = json.load(open(M / f))["results"]
        for lang in ["ar", "zh", "hi", "th", "de", "es"]:
            rs = [r for r in rows if r["lang"] == lang]
            for r in rng.sample(rs, PER_CELL):
                items.append({"source": f, "task": "niah", "lang": lang, "key": r["idx"],
                              "question": XQ_EN[r["idx"]]["question"], "pred": r["pred"],
                              "gold": XQ[lang][r["idx"]]["answers"]["text"],
                              "en_gold": XQ_EN[r["idx"]]["answers"]["text"],
                              "native_gold": r["answer"]})
    qs = {}
    for f in MLQA:
        rows = json.load(open(M / f))["results"]
        for lang in ["ar", "zh", "hi", "vi", "de", "es"]:
            qs.setdefault(lang, mlqa_questions(lang))
            rs = [r for r in rows if r["lang"] == lang]
            for r in rng.sample(rs, PER_CELL):
                items.append({"source": f, "task": "mlqa", "lang": lang, "key": r["id"],
                              "question": qs[lang][r["id"]], "pred": r["pred"], "gold": r["answers"],
                              "en_gold": r["en_answers"], "native_gold": r["answers"][0]})
    return items


PROMPT = """You are grading answers to a reading-comprehension question. The question was asked in English about a passage written in {lang}. A correct answer may be written in {lang} or in English, as long as it means the same thing as the reference answer.

Question: {question}
Reference answer ({lang}): {native}
Reference answer (English): {english}
Candidate answer: {pred}

Does the candidate give the same answer as the reference? Small differences in wording, articles, or a shorter name that clearly refers to the same thing are fine. An answer that is wrong, refers to something else, or is empty is not. Reply with only YES or NO."""


def judge(items):
    import torch
    from raww.qa_utils import load_model_and_tokenizer
    model, tok = load_model_and_tokenizer("Qwen/Qwen2.5-32B-Instruct")
    tok.padding_side = "left"
    yes = tok.encode("YES", add_special_tokens=False)[0]
    no = tok.encode("NO", add_special_tokens=False)[0]
    for i in range(0, len(items), 16):
        batch = items[i:i + 16]
        prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(
            lang=NAME[it["lang"]], question=it["question"], native=" / ".join(it["gold"]),
            english=" / ".join(it["en_gold"]), pred=it["pred"] or "(empty)")}],
            tokenize=False, add_generation_prompt=True) for it in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :]
        for it, lg in zip(batch, logits):
            it["judge_yes_logit_margin"] = float(lg[yes] - lg[no])
            it["judge"] = "YES" if lg[yes] > lg[no] else "NO"
        print(f"{i + len(batch)}/{len(items)}", flush=True)


if __name__ == "__main__":
    items = build_sample()
    judge(items)
    json.dump(items, open(M / "judge_sample.json", "w"), ensure_ascii=False, indent=1)
    human = random.Random(1).sample(items, 100)
    with open(ROOT / "notes/human_check.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "lang", "question", "reference_native", "reference_english", "prediction",
                    "your_judgment (YES/NO)"])
        for n, it in enumerate(human):
            w.writerow([n, NAME[it["lang"]], it["question"], " / ".join(it["gold"]),
                        " / ".join(it["en_gold"]), it["pred"], ""])
    json.dump([{"row": n, "source": it["source"], "lang": it["lang"], "key": it["key"]}
               for n, it in enumerate(human)], open(M / "human_check_keys.json", "w"), indent=1)
    print("wrote metrics/judge_sample.json and notes/human_check.csv")
