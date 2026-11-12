"""Independent LLM-judge check of the 'fair' scores outside NIAH (persona review, round 4).

Judge: Qwen2.5-72B-Instruct via vLLM, greedy; label YES if P(YES) > P(NO) from the first-token
log-probabilities. Two seeded samples, the same items for every model so model comparisons are paired:
  harness  lm-evaluation-harness MLQA, English question over an ar/zh/hi passage, per-model set of
           analysis/scale_analysis.py (33 runs), N_ITEMS items per language
  xmrc     Gao et al. reproduction (English passage, question in one of 11 languages), Llama-3.1 8B base,
           70B base with their prompt and with the 8B prompt, 70B Instruct; N_ITEMS items per language
The judge sees the question, both references (passage language and question language) and the candidate,
and is told that a correct answer may be in either language. Writes metrics/judge_r4.json.

Usage (GPU): .venv-vllm/bin/python analysis/judge_round4.py
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from scale_analysis import configs, load_samples, RES  # noqa: E402

N_ITEMS = 80
NAME = {"ar": "Arabic", "zh": "Chinese", "hi": "Hindi", "en": "English", "de": "German", "es": "Spanish",
        "vi": "Vietnamese", "el": "Greek", "ro": "Romanian", "ru": "Russian", "th": "Thai", "tr": "Turkish"}
X = ["de", "es", "vi", "zh", "hi", "ar", "el", "ro", "ru", "th", "tr"]
JUDGE = "Qwen/Qwen2.5-72B-Instruct"

PROMPT = """You are grading answers to a reading-comprehension question. The question was asked in {qlang} about a passage written in {plang}. A correct answer may be written in {plang} or in {qlang}, as long as it means the same thing as the reference answer.

Question: {question}
Reference answer ({plang}): {pref}
Reference answer ({qlang}): {qref}
Candidate answer: {pred}

Does the candidate give the same answer as the reference? Small differences in wording, articles, or a shorter name that clearly refers to the same thing are fine. An answer that is wrong, refers to something else, or is empty is not. Reply with only YES or NO."""


def pred_of(x):
    r = x["filtered_resps"][0]
    return (r if isinstance(r, str) else r[0]).strip()


def harness_items():
    cfg = configs()
    names = [n for n, r in cfg.items() if r["chat"] or r["kind"] == "base"]
    items, rng = [], random.Random(11)
    for lang in ["ar", "zh", "hi"]:
        per_model = {n: load_samples(RES / f"mlqa_sa_{n}", f"mlqa_sa_{lang}_en") for n in names}
        ids = sorted(range(len(per_model[names[0]])))
        pick = sorted(rng.sample(ids, N_ITEMS))
        for n in names:
            s = per_model[n]
            for i in pick:
                x = s[i]
                items.append({"study": "harness", "model": n, "lang": lang, "id": x["doc"]["id"],
                              "question": x["doc"]["question"], "pred": pred_of(x),
                              "pref": x["doc"]["answers"], "qref": x["doc"]["alt_answers"],
                              "plang": lang, "qlang": "en", "f1": x["f1"], "f1_sa": x["f1_sa"],
                              "english": x["english_output"]})
    return items


def xmrc_items():
    xq = {l: {d["id"]: d for d in json.load(open(ROOT / "data" / "xquad_json" / f"{l}.json"))} for l in X}
    summ = json.load(open(ROOT / "metrics" / "xmrc_summary.json"))
    runs = {"llama-3.1-base-8b": ("llama-3.1-base-8b", "", summ["models"]["llama-3.1-base-8b"]["templates"]),
            "llama-3.1-base-70b": ("llama-3.1-base-70b", "", summ["models"]["llama-3.1-base-70b"]["templates"]),
            "llama-3.1-base-70b-p8b": ("llama-3.1-base-70b", "-p8b", summ["prompt_matched"]["llama-3.1-base-70b"]["templates"]),
            "llama-3.1-instruct-70b": ("llama-3.1-instruct-70b", "", summ["models"]["llama-3.1-instruct-70b"]["templates"])}
    loaded = {}
    for key, (m, tag, tm) in runs.items():
        files = {v: json.load(open(ROOT / "metrics" / f"xmrc_{m}{'-v1' if v == 'v1' else ''}{tag}.json"))["samples"]
                 for v in set(tm.values())}
        loaded[key] = {l: {r["id"]: r for r in files[tm[l]][l]} for l in X}
    items, rng = [], random.Random(12)
    for l in X:
        common = sorted(set.intersection(*[set(loaded[k][l]) for k in loaded]))
        for i in sorted(rng.sample(common, N_ITEMS)):
            for key in loaded:
                r = loaded[key][l][i]
                items.append({"study": "xmrc", "model": key, "lang": l, "id": i, "question": xq[l][i]["question"],
                              "pred": r["answer"], "pref": [r["ref"]], "qref": [r["x_ref"]], "plang": "en", "qlang": l,
                              "f1": r["f1"], "f1_sa": r["f1_sa"], "english": r["english"]})
    return items


def main():
    from vllm import LLM, SamplingParams
    items = harness_items() + xmrc_items()
    llm = LLM(model=JUDGE, tensor_parallel_size=4, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.9)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(
        qlang=NAME[it["qlang"]], plang=NAME[it["plang"]], question=it["question"],
        pref=" / ".join(it["pref"]) or "(none)", qref=" / ".join(it["qref"]) or "(none)",
        pred=it["pred"][:600] or "(empty)")}], tokenize=False, add_generation_prompt=True) for it in items]
    outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=1, logprobs=20))
    for it, o in zip(items, outs):
        lp = o.outputs[0].logprobs[0]
        tops = {v.decoded_token.strip(): v.logprob for v in lp.values()}
        yes, no = tops.get("YES", -1e9), tops.get("NO", -1e9)
        it["judge"] = "YES" if yes > no else "NO"
        it["judge_margin"] = float(yes - no)
    json.dump(items, open(ROOT / "metrics" / "judge_r4.json", "w"), ensure_ascii=False)
    print(len(items), "judged")


if __name__ == "__main__":
    main()
