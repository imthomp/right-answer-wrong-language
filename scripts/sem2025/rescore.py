"""Rescore the *SEM 2025 rerun (generate.py outputs) with their metric and with ours.

Their metric is their own code, imported unchanged: clean_output + compute_metrics (SQuAD-style whitespace-token F1;
unanswerable items count as correct only if the cleaned output is empty), from their src/preprocessing/evaluating.py.
Ours, on answerable items:
  english_output  share of non-empty answers whose letters are > 80% ASCII (only meaningful for non-Latin passages)
  f1_sa           best of their F1 against the passage-language gold and against the parallel English gold
                  (XQuAD ids are shared, so the English gold is the en_en answer with the same id)
  f1_seg          their F1 after splitting CJK and Thai characters into tokens (whitespace F1 gives unsegmented
                  scripts all-or-nothing credit)
  f1_sa_seg       both corrections
Usage: python rescore.py NAME [--types ...]  -> SEM_OUT/scores/NAME.json and a printed per-direction summary.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

SEM_REPO = Path(os.environ.get("SEM_REPO", "/nobackup/autodelete/usr/it238/sem2025_run/repo"))
SEM_OUT = Path(os.environ.get("SEM_OUT", "/nobackup/autodelete/usr/it238/sem2025_run/out"))
sys.path.insert(0, str(SEM_REPO / "src" / "preprocessing"))
from evaluating import clean_output, compute_metrics, f1_score  # noqa: E402

UNSEG = re.compile(r"([฀-๿぀-ヿ㐀-鿿豈-﫿])")


def is_english(text):
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) / len(letters) > 0.8


def seg(text):
    return UNSEG.sub(r" \1 ", text)


def score_pair(name, pair, ptype, en_gold):
    rows = [json.loads(line) for line in open(SEM_OUT / "prompts" / f"{pair}.jsonl")]
    raw = json.load(open(SEM_OUT / "preds" / name / f"{pair}.{ptype}.json"))
    rows = [r for r in rows if r["id"] in raw]
    preds = clean_output([{"outputs": [raw[r["id"]]]} for r in rows])
    golds = [r["gold"] for r in rows]
    theirs = compute_metrics(preds, [0.0] * len(preds), golds)
    ans = [(p, r) for p, r in zip(preds, rows, strict=True) if r["answerable"]]
    n = len(ans)
    nonempty = [p for p, _ in ans if p.strip()]
    out = {"n": len(rows), "n_answerable": n, "theirs": theirs,
           "english_output": 100 * sum(map(is_english, nonempty)) / max(len(nonempty), 1),
           "answered_pct": 100 * len(nonempty) / max(n, 1)}
    f = {"f1": 0.0, "f1_sa": 0.0, "f1_seg": 0.0, "f1_sa_seg": 0.0}
    for p, r in ans:
        g, e = r["gold"], en_gold.get(r["id"], "")
        nat, nat_seg = f1_score(p, g), f1_score(seg(p), seg(g))
        alt = f1_score(p, e) if e else 0.0
        f["f1"] += nat
        f["f1_sa"] += max(nat, alt)
        f["f1_seg"] += nat_seg
        f["f1_sa_seg"] += max(nat_seg, alt)
    out.update({k: 100 * v / max(n, 1) for k, v in f.items()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--types", nargs="+", default=["Regular-Prompt", "Hint-Prompt"])
    a = ap.parse_args()
    en_gold = {json.loads(line)["id"]: json.loads(line)["gold"] for line in open(SEM_OUT / "prompts" / "en_en.jsonl")}
    res = {}
    for f in sorted((SEM_OUT / "preds" / a.name).glob("*.json")):
        if f.name.startswith("_"):
            continue
        pair, ptype = f.name[: -len(".json")].split(".", 1)
        if ptype in a.types:
            res[f"{pair}.{ptype}"] = score_pair(a.name, pair, ptype, en_gold)
    (SEM_OUT / "scores").mkdir(exist_ok=True)
    json.dump(res, open(SEM_OUT / "scores" / f"{a.name}.json", "w"), indent=1)
    print(f"{'pair.type':32s} {'their_HasAns':>12s} {'f1':>6s} {'f1_sa':>6s} {'f1_seg':>6s} {'sa_seg':>6s} {'eng%':>5s}")
    for k, v in res.items():
        print(f"{k:32s} {v['theirs']['f1_has_ans']:12.2f} "
              f"{v['f1']:6.1f} {v['f1_sa']:6.1f} {v['f1_seg']:6.1f} {v['f1_sa_seg']:6.1f} {v['english_output']:5.0f}")


if __name__ == "__main__":
    main()
