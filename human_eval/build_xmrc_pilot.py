"""Pilot for the reproduced-study batch: PILOT_ITEMS items in the same format as batch_xmrc.tsv (three Llama-3.1
answers to rank; mteval rank mode), drawn from judged items whose answers differ and that are NOT in
batch_xmrc.tsv, so pilot and main round never share an item. Pilot labels are for checking the
instructions, not for the analysis.
Writes human_eval/pilot/pilot_xmrc.tsv and human_eval/pilot/key_pilot_xmrc.json.
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "human_eval"))
from build_xmrc_batch import SYSTEMS, NAME, MAX_CHARS, same_key, clean  # noqa: E402

PILOT_ITEMS = 30


def main():
    shown = {(it["lang"], it["id"]) for it in json.load(open(ROOT / "human_eval" / "key_xmrc.json"))["items"]}
    en_q = {d["id"]: d["question"] for d in json.load(open(ROOT / "data" / "xquad_json" / "en.json"))}
    by = defaultdict(dict)
    for x in json.load(open(ROOT / "metrics" / "judge_r4.json")):
        if x["study"] == "xmrc" and x["model"] in SYSTEMS.values():
            by[(x["lang"], x["id"])][x["model"]] = x
    cand = sorted(k for k in by if k not in shown and len({same_key(by[k][m]["pred"]) for m in SYSTEMS.values()}) > 1)
    rng = random.Random("xmrc-pilot-2026")
    pick = rng.sample(cand, PILOT_ITEMS)
    lines, key = [], []
    for n, (lang, i) in enumerate(pick, 1):
        rec = by[(lang, i)]
        cols = list(SYSTEMS)
        rng.shuffle(cols)
        src = " | ".join([f"[item {n:03d}]", f"Question (asked in {NAME[lang]}; English version): {clean(en_q[i])}",
                          f"Reference (English): {clean(' / '.join(rec[SYSTEMS['base8']]['pref']))}",
                          f"Reference ({NAME[lang]}): {clean(' / '.join(rec[SYSTEMS['base8']]['qref']))}"])
        lines.append([src] + [clean(rec[SYSTEMS[c]]["pred"], MAX_CHARS) for c in cols])
        key.append({"item": n, "lang": lang, "id": i, "columns": cols})
    out = ROOT / "human_eval" / "pilot"
    out.mkdir(exist_ok=True)
    with open(out / "pilot_xmrc.tsv", "w", encoding="utf-8") as f:
        f.write("source\tsystem_A\tsystem_B\tsystem_C\n")
        for l in lines:
            f.write("\t".join(l) + "\n")
    json.dump({"note": "pilot only; items disjoint from batch_xmrc", "items": key},
              open(out / "key_pilot_xmrc.json", "w"), ensure_ascii=False, indent=1)
    print(f"pilot: {len(lines)} items from {len(cand)} candidates outside batch_xmrc")


if __name__ == "__main__":
    main()
