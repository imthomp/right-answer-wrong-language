"""Translation-based scoring check (MLNeedle-style): translate every non-English prediction to
English with NLLB, so it can be scored against the parallel XQuAD-English gold.

For non-Latin haystacks, predictions already in English script (>80% ASCII letters) are kept
as-is. German/Spanish predictions are always translated, since the ASCII test cannot tell them
from English. Writes metrics/v2_translated_preds.json:
{"<lang>\\t<pred>": "<english translation>"} over all unique predictions in the v2 files.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # raww package  # noqa: E401,E702

import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from raww.translate import translate_batch  # noqa: E402

OUT = ROOT / "metrics" / "v2_translated_preds.json"


def is_english(pred):
    letters = [c for c in pred if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) / len(letters) > 0.8


todo = {}
for f in sorted(glob.glob(str(ROOT / "metrics" / "preds_phase[QRSU]_*.json"))
                + glob.glob(str(ROOT / "metrics" / "mlqa_*.json"))):
    for r in json.load(open(f))["results"]:
        # Latin-script langs (de/es/vi): always translate (German/Spanish output looks "English" to the ASCII test)
        if not r["pred"].strip() or (r["lang"] not in ("de", "es", "vi") and is_english(r["pred"])):
            continue
        todo.setdefault(r["lang"], set()).add(r["pred"])

cache = json.load(open(OUT)) if OUT.exists() else {}
for lang, preds in todo.items():
    preds = sorted(p for p in preds if f"{lang}\t{p}" not in cache)
    print(f"{lang}: translating {len(preds)} unique predictions", flush=True)
    for i in range(0, len(preds), 512):
        chunk = preds[i:i + 512]
        for p, t in zip(chunk, translate_batch(chunk, lang, "eng_Latn", max_length=128, batch_size=64)):
            cache[f"{lang}\t{p}"] = t
        OUT.write_text(json.dumps(cache, ensure_ascii=False))
print(f"wrote {len(cache)} translations -> {OUT}")
