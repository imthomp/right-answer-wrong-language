"""Machine-translation glosses for non-English answers in the human-evaluation sheets (pilot finding:
annotators marked down correct answers in scripts they cannot read).

Collects every answer shown in the main batches (key_harness_strat.json, key_xmrc.json) and in the second
pilot (pilot2/key_pilot2_*.json, built by build_sheets.py --select), detects its language with Lingua
among the study's 12 languages, and translates every answer into English with Qwen2.5-7B-Instruct (few-shot,
greedy; NLLB added content to one-word inputs in the pilot) except ASCII-only answers the detector is confident
(>= LATIN_MIN_CONF) are English. Sentences of 5+ words the LLM leaves untranslated fall back to NLLB-600M
(marked "by": "nllb"); outputs still not in English get no gloss. Glosses are
shown to annotators as "machine translation", never as the reference. Answers already glossed are kept.
Writes human_eval/glosses.json: {answer text: {"lang": detected, "gloss": English text or null}}.

Usage (GPU node): .venv-vllm/bin/python human_eval/make_glosses.py
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # raww package  # noqa: E401,E702
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
HE = ROOT / "human_eval"
MAX_CHARS = 600


def shown_answers():
    texts = set()
    for r in json.load(open(HE / "key_harness_strat.json"))["rows"]:
        texts.add(r["pred"])
    for it in json.load(open(HE / "key_xmrc.json"))["items"]:
        texts.update(s["pred"] for s in it["systems"].values())
    for f in (HE / "pilot2").glob("key_pilot2_*.json"):
        d = json.load(open(f))
        for r in d.get("rows", []):
            texts.add(r["pred"])
        for it in d.get("items", []):
            texts.update(it["preds"].values())
    return sorted(t for t in texts if any(c.isalpha() for c in t))


NLLB = {"ar": "arb_Arab", "zh": "zho_Hans", "hi": "hin_Deva", "th": "tha_Thai", "de": "deu_Latn", "es": "spa_Latn",
        "ru": "rus_Cyrl", "vi": "vie_Latn", "el": "ell_Grek", "ro": "ron_Latn", "tr": "tur_Latn"}
LATIN_MIN_CONF = 0.9   # ASCII-only answers are left unglossed only if detected as English with this confidence
GLOSS_MODEL = "Qwen/Qwen2.5-7B-Instruct"
PROMPT = """Translate the text into English. It is a short answer to a question: often a name, a number or a phrase.
Translate literally, write names in English letters, keep numbers as numbers, and do not add anything.
Output only the English translation.

Text: 奥巴马
English: Obama

Text: 1992年
English: 1992

Text: 5-10 साल
English: 5-10 years

Text: نيكيل راني
English: Nikil Rani

Text: {t}
English:"""


def is_english(s):
    """Accept numbers (no letters) and text whose letters are at least 90% ASCII (keeps names like Dai Viet
    with diacritics); reject empty output and output left in the source script."""
    if not s.strip():
        return False
    letters = [c for c in s if c.isalpha()]
    return not letters or sum(c.isascii() for c in letters) / len(letters) >= 0.9


def generate(texts):
    """Glosses from an instruction-tuned LLM (greedy). Pilot tests: NLLB, the paper's translation model, turns
    one- or two-word inputs into sentences ("1992年" -> "1992 is the year."), whereas the LLM does not add
    content; outputs that are still not in English get no gloss."""
    from vllm import LLM, SamplingParams
    llm = LLM(model=GLOSS_MODEL, max_model_len=4096, gpu_memory_utilization=0.85)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(t=t[:MAX_CHARS])}], tokenize=False,
                                       add_generation_prompt=True) for t in texts]
    outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=300))
    return [o.outputs[0].text.strip().removeprefix("English:").strip() for o in outs]


def main():
    from lingua import Language, LanguageDetectorBuilder
    code = {Language.ENGLISH: "en", Language.ARABIC: "ar", Language.CHINESE: "zh", Language.HINDI: "hi",
            Language.THAI: "th", Language.GERMAN: "de", Language.SPANISH: "es", Language.RUSSIAN: "ru",
            Language.VIETNAMESE: "vi", Language.GREEK: "el", Language.ROMANIAN: "ro", Language.TURKISH: "tr"}
    det = LanguageDetectorBuilder.from_languages(*code).build()
    path = HE / "glosses.json"
    gl = json.load(open(path)) if path.exists() else {}
    todo = {}
    for t in shown_answers():
        if t in gl:
            continue
        conf = det.compute_language_confidence_values(t)
        top = conf[0] if conf else None
        lang = code.get(top.language, "en") if top else "en"
        latin = all(c.isascii() for c in t if c.isalpha())
        # pilot 2: short Spanish/Turkish/Romanian phrases and mixed-script answers went unglossed, so gloss
        # everything except ASCII-only text the detector is confident is English
        if latin and lang == "en" and top.value >= LATIN_MIN_CONF:
            gl[t] = {"lang": "en", "gloss": None}
        else:
            todo.setdefault(lang, []).append(t)
    flat = [(lang, t) for lang, ts in todo.items() for t in ts]
    failed = []
    for (lang, t), o in zip(flat, generate([t for _, t in flat])):
        ok = is_english(o) and o.lower().strip(" .") != t.lower().strip(" .")
        gl[t] = {"lang": lang, "gloss": o if ok else None}
        if not ok and len(t.split()) >= 5 and lang in NLLB:
            failed.append((lang, t))
    # fallback for full sentences the LLM left untranslated: NLLB is reliable on sentences (its problem in
    # pilot 1 was one- or two-word inputs)
    if failed:
        from raww import translate as T
        for lang, t in failed:
            o = T.translate_batch([t[:MAX_CHARS]], NLLB[lang], "eng_Latn")[0].strip()
            if is_english(o):
                gl[t] = {"lang": lang, "gloss": o, "by": "nllb"}
    print(len(flat), "translated;", sum(gl[t]["gloss"] is None for _, t in flat), "left without a gloss (output not English)")
    json.dump(gl, open(path, "w"), ensure_ascii=False, indent=1)
    print(len(gl), "answers;", sum(v["gloss"] is not None for v in gl.values()), "with glosses")


if __name__ == "__main__":
    main()
