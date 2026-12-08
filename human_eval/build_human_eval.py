"""Build pairwise mteval batches (rank mode, 2 systems, ties allowed) for the human study.

Each item: one English question about a non-Latin haystack (ar/zh/hi/th), answered by Llama-3.1-8B
en-SFT and by a "transfer" adapter (ar/zh/th-SFT on a language it was NOT trained on), on the
identical seeded example. Standard F1 says the transfer adapters win; the paper argues this is
mostly answer language. Only pairs whose answers differ after normalization are used.

Writes human_eval/batch_main.tsv (200 items: 50 per language), batch_speaker_<lang>.tsv,
and human_eval/key.json (hidden: which column is which system, golds, automatic scores).
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # raww package  # noqa: E401,E702

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from datasets import load_from_disk  # noqa: E402
from raww.qa_utils import normalize_answer  # noqa: E402

M, OUT = ROOT / "metrics", ROOT / "human_eval"
NAME = {"ar": "Arabic", "zh": "Chinese", "hi": "Hindi", "th": "Thai"}
PER_LANG = 50
XQ = {l: load_from_disk(str(ROOT / f"data/xquad/{l}")) for l in list(NAME) + ["en"]}


def clean(s):
    return " ".join(str(s).replace("\t", " ").split()) or "(empty)"


def rows(f):
    return {(r["lang"], r["Context Length"], r["Depth (%)"], r["idx"]): r["pred"]
            for r in json.load(open(M / f))["results"]}


en = rows("preds_phaseQ_en_sft_standard.json")
adapters = {a: rows(f"preds_phaseS_llama_{a}_sft.json") for a in ["ar", "zh", "th"]}
rng = random.Random(2026)
chosen = []
for lang in NAME:
    cands, seen = [], set()
    for a, preds in adapters.items():
        if a == lang:
            continue
        for k, p in preds.items():
            if k[0] != lang or (lang, k[3], a) in seen:
                continue
            if normalize_answer(p) == normalize_answer(en[k]):
                continue
            seen.add((lang, k[3], a))
            cands.append((k, a))
    for k, a in rng.sample(cands, PER_LANG):
        chosen.append({"key": k, "adapter": a, "en_pred": en[k], "tr_pred": adapters[a][k]})
rng.shuffle(chosen)

key, lines = [], []
# mteval already shuffles display order in the browser (src/frontend/src/qa.jsx, shuffleArray). As a
# safeguard against a deployed build without that shuffle, we also randomize which system is in column
# A per item (separate RNG, so the item selection above is unchanged); the key records the assignment.
swap_rng = random.Random("column-order-2026")
for n, c in enumerate(chosen, 1):
    lang, length, depth, idx = c["key"]
    gold, en_gold = XQ[lang][idx]["answers"]["text"], XQ["en"][idx]["answers"]["text"]
    source = " | ".join([f"[item {n:03d}]", f"Question: {clean(XQ['en'][idx]['question'])}",
                         f"Reference ({NAME[lang]}): {clean(' / '.join(gold))}",
                         f"Reference (English): {clean(' / '.join(en_gold))}"])
    a_is = "transfer" if swap_rng.random() < 0.5 else "en_sft"
    a, b = (c["tr_pred"], c["en_pred"]) if a_is == "transfer" else (c["en_pred"], c["tr_pred"])
    lines.append((lang, source, clean(a), clean(b)))
    key.append({"item": n, "lang": lang, "length": length, "depth": depth, "idx": idx,
                "transfer_adapter": f"{c['adapter']}-SFT", "en_sft_pred": c["en_pred"],
                "transfer_pred": c["tr_pred"], "gold": gold, "en_gold": en_gold, "column_A": a_is})


def write(path, ls):
    with open(path, "w", encoding="utf-8") as f:
        f.write("source\tsystem_A\tsystem_B\n")   # which system is in column A: key.json "column_A"
        for _, src, a, b in ls:
            f.write(f"{src}\t{a}\t{b}\n")


write(OUT / "batch_main.tsv", lines)
for lang in NAME:
    write(OUT / f"batch_speaker_{lang}.tsv", [x for x in lines if x[0] == lang])
json.dump(key, open(OUT / "key.json", "w"), ensure_ascii=False, indent=1)
print(f"{len(lines)} pairwise items; per language:", {l: sum(x[0] == l for x in lines) for l in NAME},
      "| adapters:", {a: sum(k['transfer_adapter'] == f'{a}-SFT' for k in key) for a in adapters})
