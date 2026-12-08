"""Translate XOR-TyDi predictions to English with NLLB-200 (distilled 600M), for a translation-based
script-aware score (as MLNeedle and Appendix B). Collects the distinct predictions of every run in
results_scale/xor_rc_*/ and writes metrics/xor_translated_preds.json: {"<lang>\\t<pred>": translation}.

Non-Latin languages: only predictions that are not already English (letters <= 80% ASCII) are
translated. Finnish is Latin-script, so the English test cannot separate it from English; all Finnish
predictions are translated.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # raww package  # noqa: E401,E702
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from raww.translate import translate_batch  # noqa: E402

NLLB = {"ar": "ara_Arab", "bn": "ben_Beng", "fi": "fin_Latn", "ja": "jpn_Jpan", "ko": "kor_Hang",
        "ru": "rus_Cyrl", "te": "tel_Telu"}


def is_english(text):
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) / len(letters) > 0.8


def pred_of(sample):
    r = sample["filtered_resps"][0]
    return (r if isinstance(r, str) else r[0]).strip()


def main():
    todo = {l: set() for l in NLLB}
    for f in glob.glob(str(ROOT / "results_scale" / "xor_rc_*" / "*" / "samples_xor_rc_*.jsonl")):
        for line in open(f):
            s = json.loads(line)
            lang, p = s["doc"]["lang"], pred_of(s)
            if p and (lang == "fi" or not is_english(p)):
                todo[lang].add(p)
    out_path = ROOT / "metrics" / "xor_translated_preds.json"
    out = json.load(open(out_path)) if out_path.exists() else {}
    for lang, preds in todo.items():
        preds = sorted(p for p in preds if f"{lang}\t{p}" not in out)
        print(lang, len(preds), "to translate", flush=True)
        for i in range(0, len(preds), 512):
            chunk = preds[i:i + 512]
            for p, t in zip(chunk, translate_batch(chunk, NLLB[lang], "eng_Latn", max_length=128, batch_size=64)):
                out[f"{lang}\t{p}"] = t
            json.dump(out, open(out_path, "w"), ensure_ascii=False)
    print("translations:", len(out))


if __name__ == "__main__":
    main()
