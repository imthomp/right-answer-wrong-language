"""Contamination-free needles (persona review, round 4): invented facts with non-numeric answers, written in
parallel in English and the six haystack languages, so that a correct answer can only come from reading.

1. Facts are built here from templates with invented names (random syllables) and ordinary words (materials,
   professions, animals, colours); the association is fictional, so it cannot be recalled.
2. Qwen2.5-72B-Instruct (vLLM) writes a short encyclopedic passage around each fact in English, then translates
   it into each language, wrapping the answer phrase in [[ ]].
3. Checks: the English passage contains the fact sentence verbatim and the answer exactly once (common
   nouns otherwise recur and get bracketed twice); each translation contains exactly one [[...]] span,
   which becomes the native answer; names in non-Latin scripts must not be left in Latin script. A failed
   translation is retried up to RETRIES times with sampling.
4. Facts are oversampled (N_FACTS) and the kept ones capped at PER_TYPE per type, so that name answers
   (founder, birthplace: an English answer would need back-transliteration of an invented name) and
   common-noun answers (material, profession, emblem, colour: an English answer is a translation) are
   balanced.
Writes data/synthetic_needles.json: [{id, type, question, answer_en, passage: {lang: text},
answer: {lang: native answer}}], keeping facts that pass the checks in all six languages, and
data/synthetic_needles_log.json with every rejection and its reason.

Usage (GPU): .venv-vllm/bin/python analysis/make_synthetic_needles.py
"""
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LANGS = {"ar": "Arabic", "zh": "Chinese", "hi": "Hindi", "th": "Thai", "de": "German", "es": "Spanish"}
N_FACTS = 720
PER_TYPE = 45
RETRIES = 3
MODEL = "Qwen/Qwen2.5-72B-Instruct"

ONSETS = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "br", "dr", "kr", "tr", "st", "sh"]
VOWELS = ["a", "e", "i", "o", "u", "ai", "ou"]
CODAS = ["", "", "n", "r", "l", "s", "m", "k"]
MATERIALS = ["copper", "cedar wood", "green glass", "white marble", "bronze", "black slate", "red clay", "silver", "oak", "limestone"]
PROFESSIONS = ["a beekeeper", "a lighthouse keeper", "a bookbinder", "a ferry pilot", "a glassblower", "a cartographer",
               "a stonemason", "a violin maker", "a tea merchant", "a schoolteacher"]
ANIMALS = ["a heron", "a lynx", "a tortoise", "a falcon", "a salmon", "a fox", "a stag", "an owl", "a dolphin", "a beetle"]
COLOURS = ["indigo", "amber", "crimson", "olive green", "saffron yellow", "slate grey", "turquoise", "violet"]


def word(rng, syllables):
    return "".join(rng.choice(ONSETS) + rng.choice(VOWELS) + rng.choice(CODAS) for _ in range(syllables)).capitalize()


def fact(rng, i):
    person = f"{word(rng, 2)} {word(rng, 2)}"
    place, town, org = word(rng, 3), word(rng, 2), f"{word(rng, 2)} Guild"
    kind = ["founder", "material", "profession", "birthplace", "emblem", "colour"][i % 6]
    if kind == "founder":
        return kind, f"The town of {place} was founded by {person}.", f"Who founded the town of {place}?", person
    if kind == "material":
        m = rng.choice(MATERIALS)
        return kind, f"The bell tower of {place} is made of {m}.", f"What is the bell tower of {place} made of?", m
    if kind == "profession":
        p = rng.choice(PROFESSIONS)
        return kind, f"Before entering politics, {person} worked as {p}.", f"What did {person} work as before entering politics?", p.split(" ", 1)[1]
    if kind == "birthplace":
        return kind, f"{person} was born in the village of {town}.", f"In which village was {person} born?", town
    if kind == "emblem":
        a = rng.choice(ANIMALS)
        return kind, f"The emblem of the {org} shows {a}.", f"What animal does the emblem of the {org} show?", a.split(" ", 1)[1]
    c = rng.choice(COLOURS)
    return kind, f"The doors of the {org} hall are painted {c}.", f"What colour are the doors of the {org} hall?", c


WRITE = """Write a short encyclopedic paragraph (70 to 110 words) about a fictional subject. It must contain this sentence exactly: "{fact}" Add two or three other plausible but invented details. Do not use the words "{answer}" anywhere else in the paragraph. Do not mention that anything is fictional. Output only the paragraph."""
TRANSLATE = """Translate the following paragraph into {lang}. Wrap the translation of the phrase "{answer}" in double square brackets, like [[...]], exactly once. Write invented names in the {lang} script{latin_note}. Output only the translation.

{passage}"""


def main():
    from vllm import LLM, SamplingParams
    rng = random.Random(2026)
    facts = [dict(zip(["type", "fact", "question", "answer_en"], fact(rng, i)), id=i) for i in range(N_FACTS)]
    llm = LLM(model=MODEL, tensor_parallel_size=4, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.9)
    tok = llm.get_tokenizer()
    chat = lambda c: tok.apply_chat_template([{"role": "user", "content": c}], tokenize=False, add_generation_prompt=True)
    sp = SamplingParams(temperature=0, max_tokens=400)
    log = []
    outs = llm.generate([chat(WRITE.format(fact=f["fact"], answer=f["answer_en"])) for f in facts], sp)
    for f, o in zip(facts, outs):
        f["passage"] = {"en": o.outputs[0].text.strip()}
    ok = []
    for f in facts:
        en = f["passage"]["en"]
        n = len(re.findall(r"\b" + re.escape(f["answer_en"].lower()) + r"\b", en.lower()))
        if f["fact"] not in en or n != 1:
            log.append({"id": f["id"], "type": f["type"], "lang": "en",
                        "reason": "fact sentence missing" if f["fact"] not in en else f"answer occurs {n} times"})
        else:
            ok.append(f)
    facts = ok
    for f in facts:
        f["answer"] = {}
    todo = [(f, l) for f in facts for l in LANGS]
    for attempt in range(RETRIES + 1):
        if not todo:
            break
        sp_t = sp if attempt == 0 else SamplingParams(temperature=0.7, top_p=0.95, max_tokens=400, seed=attempt)
        outs = llm.generate([chat(TRANSLATE.format(lang=LANGS[l], answer=f["answer_en"], passage=f["passage"]["en"],
                                                   latin_note="" if l in ("de", "es") else " (do not leave them in Latin letters)"))
                             for f, l in todo], sp_t)
        failed = []
        for (f, l), o in zip(todo, outs):
            t = o.outputs[0].text.strip()
            spans = re.findall(r"\[\[(.+?)\]\]", t)
            reason = None
            if len(spans) != 1:
                reason = f"{len(spans)} bracketed spans"
            elif l not in ("de", "es") and re.search(r"[A-Za-z]", spans[0]):
                reason = "answer left in Latin script"   # an English answer could be copied, not read
            if reason:
                log.append({"id": f["id"], "type": f["type"], "lang": l, "attempt": attempt, "reason": reason})
                failed.append((f, l))
                continue
            f["passage"][l] = t.replace("[[", "").replace("]]", "")
            f["answer"][l] = spans[0].strip()
        todo = failed
    done = [f for f in facts if all(l in f["answer"] for l in LANGS)]
    keep = []
    for k in ["founder", "material", "profession", "birthplace", "emblem", "colour"]:
        keep += [f for f in done if f["type"] == k][:PER_TYPE]
    keep.sort(key=lambda f: f["id"])
    json.dump(keep, open(ROOT / "data" / "synthetic_needles.json", "w"), ensure_ascii=False, indent=1)
    json.dump({"n_facts": N_FACTS, "n_english_ok": len(facts), "n_all_langs_ok": len(done), "n_kept": len(keep),
               "rejections": log}, open(ROOT / "data" / "synthetic_needles_log.json", "w"), ensure_ascii=False, indent=1)
    print(len(done), "of", N_FACTS, "facts pass;", len(keep), "kept; by type:",
          {k: sum(f["type"] == k for f in keep) for k in sorted({f["type"] for f in keep})})

if __name__ == "__main__":
    main()
