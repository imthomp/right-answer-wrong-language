"""Annotation spreadsheets (CSV) for the human evaluation, revised after the first pilot.

Changes from the first pilot: (1) each non-English answer carries a machine-translation gloss
(human_eval/glosses.json from make_glosses.py), because annotators marked down answers in scripts they
could not read; (2) the harness sheet asks two separate questions, whether the answer is correct and
whether it is given as just the answer, so that answer form is judged instead of ignored; (3) a
"reference problem" column lets annotators flag items whose reference looks wrong; (4) notes are free text.

  --select   choose the second pilot (PILOT2_HARNESS answers, PILOT2_XMRC items) from items used in neither
             main batch nor the first pilot, with at least half the answers non-English; writes
             pilot2/key_pilot2_harness.json and pilot2/key_pilot2_xmrc.json
  (default)  write sheets: sheets/harness_main.csv, sheets/xmrc_main.csv, pilot2/pilot2_harness.csv,
             pilot2/pilot2_xmrc.csv (needs glosses.json covering every shown answer)
"""
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HE = ROOT / "human_eval"
sys.path.insert(0, str(HE))
sys.path.insert(0, str(ROOT / "analysis"))
from build_harness_batch_strat import answers_for, clean, MAX_CHARS  # noqa: E402
from build_xmrc_batch import SYSTEMS, NAME as XNAME, same_key  # noqa: E402

PILOT2_HARNESS, PILOT2_XMRC = 15, 10
HNAME = {"ar": "Arabic", "zh": "Chinese", "hi": "Hindi"}


def non_english(t):
    letters = [c for c in t if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) / len(letters) <= 0.8


def select():
    rng = random.Random("pilot2-2026")
    used_h = {tuple(i) for i in json.load(open(HE / "key_harness_strat.json"))["items"]}
    used_h |= {(r["lang"], r["id"]) for r in json.load(open(HE / "pilot" / "key_pilot_harness.json"))["rows"]}
    by = defaultdict(list); bx = defaultdict(dict)
    for x in json.load(open(ROOT / "metrics" / "judge_r4.json")):
        if x["study"] == "harness":
            by[(x["lang"], x["id"])].append(x)
        elif x["model"] in SYSTEMS.values():
            bx[(x["lang"], x["id"])][x["model"]] = x
    rows = answers_for(sorted(k for k in by if k not in used_h), by)
    ne = [r for r in rows if non_english(r["pred"])]
    dis = [r for r in rows if not r["stratum"].startswith("agree") and not non_english(r["pred"])]
    pick = rng.sample(ne, PILOT2_HARNESS // 2 + 1) + rng.sample(dis, PILOT2_HARNESS - PILOT2_HARNESS // 2 - 1)
    rng.shuffle(pick)
    for n, r in enumerate(pick, 1):
        r["row"] = n
    (HE / "pilot2").mkdir(exist_ok=True)
    json.dump({"note": "second pilot; disjoint from main batches and first pilot", "rows": pick},
              open(HE / "pilot2" / "key_pilot2_harness.json", "w"), ensure_ascii=False, indent=1)
    used_x = {(i["lang"], i["id"]) for i in json.load(open(HE / "key_xmrc.json"))["items"]}
    used_x |= {(i["lang"], i["id"]) for i in json.load(open(HE / "pilot" / "key_pilot_xmrc.json"))["items"]}
    cand = [k for k in sorted(bx) if k not in used_x and len({same_key(bx[k][m]["pred"]) for m in SYSTEMS.values()}) > 1]
    with_ne = [k for k in cand if any(non_english(bx[k][m]["pred"]) for m in SYSTEMS.values())]
    others = [k for k in cand if k not in set(with_ne)]
    pickx = rng.sample(with_ne, PILOT2_XMRC // 2) + rng.sample(others, PILOT2_XMRC - PILOT2_XMRC // 2)
    rng.shuffle(pickx)
    items = []
    for n, (lang, i) in enumerate(pickx, 1):
        rec = bx[(lang, i)]; cols = list(SYSTEMS); rng.shuffle(cols)
        items.append({"item": n, "lang": lang, "id": i, "columns": cols, "pref": rec[SYSTEMS["base8"]]["pref"],
                      "qref": rec[SYSTEMS["base8"]]["qref"], "preds": {c: rec[SYSTEMS[c]]["pred"] for c in cols}})
    json.dump({"note": "second pilot; disjoint from batch_xmrc and the first pilot", "items": items},
              open(HE / "pilot2" / "key_pilot2_xmrc.json", "w"), ensure_ascii=False, indent=1)
    print(f"pilot2: {len(pick)} harness answers ({sum(non_english(r['pred']) for r in pick)} non-English), {len(items)} xmrc items")


def gloss_of(gl, t):
    g = gl.get(t)
    if g is None and any(c.isalpha() for c in t):
        raise KeyError(f"no gloss entry for answer: {t[:60]!r} (run make_glosses.py)")
    return clean(g["gloss"], MAX_CHARS) if g and g["gloss"] else ""


def harness_sheet(rows, path, gl):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["row", "question", "reference (passage language)", "reference (English)", "answer",
                    "machine translation of answer", "correct? (1-4)", "just the answer? (y/n)",
                    "reference problem? (x)", "note"])
        for r in rows:
            w.writerow([f"{r['row']:04d}", clean(r["question"]), clean(" / ".join(r["pref"])), clean(" / ".join(r["qref"])),
                        clean(r["pred"], MAX_CHARS), gloss_of(gl, r["pred"]), "", "", "", ""])


def xmrc_sheet(items, path, gl, en_q):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["item", "question (English version)", "reference (English)", "reference (question language)",
                    "answer A", "A machine translation", "answer B", "B machine translation", "answer C",
                    "C machine translation", "rank A", "rank B", "rank C", "reference problem? (x)", "note"])
        for it in items:
            preds = [it["preds"][c] for c in it["columns"]]
            row = [f"{it['item']:03d}", clean(en_q[it["id"]]), clean(" / ".join(it["pref"])), clean(" / ".join(it["qref"]))]
            for p in preds:
                row += [clean(p, MAX_CHARS), gloss_of(gl, p)]
            w.writerow(row + ["", "", "", "", ""])


def write():
    gl = json.load(open(HE / "glosses.json"))
    en_q = {d["id"]: d["question"] for d in json.load(open(ROOT / "data" / "xquad_json" / "en.json"))}
    (HE / "sheets").mkdir(exist_ok=True)
    harness_sheet(json.load(open(HE / "key_harness_strat.json"))["rows"], HE / "sheets" / "harness_main.csv", gl)
    xm = json.load(open(HE / "key_xmrc.json"))["items"]
    for it in xm:
        it["preds"] = {c: it["systems"][c]["pred"] for c in it["columns"]}
    xmrc_sheet(xm, HE / "sheets" / "xmrc_main.csv", gl, en_q)
    harness_sheet(json.load(open(HE / "pilot2" / "key_pilot2_harness.json"))["rows"], HE / "pilot2" / "pilot2_harness.csv", gl)
    xmrc_sheet(json.load(open(HE / "pilot2" / "key_pilot2_xmrc.json"))["items"], HE / "pilot2" / "pilot2_xmrc.csv", gl, en_q)
    print("sheets written")


if __name__ == "__main__":
    select() if "--select" in sys.argv else write()
