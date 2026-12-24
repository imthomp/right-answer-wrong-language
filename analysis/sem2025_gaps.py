"""English-Contexts vs English-Questions gaps in the rerun of Gorodissky, Sulem & Roth (*SEM 2025), under their
metric and ours, with item-bootstrap intervals. Feeds the Sem* macros (generate_macros_v2.py).

Setting (scripts/sem2025/): MiXQuAD, 12 languages incl. English, few-shot Regular prompt, greedy decoding, their prompt
builder, answer cleaning and F1 imported unchanged. File X_Y = question in X, passage in Y.
  EQ (English Questions)  en_Y, Y in the 12 languages      EC (English Contexts)  X_en, X in the 12 languages
Each side is the mean over its 12 directions (en_en is on both sides, as in their Tables 4-5) of the mean over the
answerable items (their "HasAns" F1). Gap = EC - EQ (their claim: EC > EQ).

Scores per answerable item:
  f1      their F1 (SQuAD whitespace-token F1 after their normalisation) against the passage-language gold
  sa      best of f1 and their F1 against the parallel gold in the question's language (same XQuAD id: en_en for
          English questions, en_X for questions in X). Symmetric since 2026-12-24: before, the alternative gold was
          always English, so on the English-context side (X_en) answers in the question's language got no credit
          (fixed 2026-12-24; regression tests in tests/test_sem2025_gaps.py)
  f1_seg  f1 after splitting CJK and Thai characters on both sides, no other-language credit (segmentation alone)
  sa_seg  sa after splitting CJK and Thai characters into tokens on both sides (whitespace F1 gives
          unsegmented scripts all-or-nothing credit)
  sa_wseg robustness: as sa_seg but with word segmentation instead of characters (Chinese: jieba 0.42.1 default
          dictionary; Thai: PyThaiNLP newmm), applied to answer and gold alike
English output: share of non-empty answers whose letters are > 80% ASCII, EQ directions with a non-Latin passage.

Intervals: 95% percentile bootstrap resampling XQuAD question ids (shared by all 23 directions, so EQ and EC stay
paired), 2,000 draws, seed 7.

Inputs (private archive; see notes/HANDOFF.md): $SEM_ARCHIVE/preds/<model>/<pair>.Regular-Prompt.json,
$SEM_ARCHIVE/gold.json.gz, $SEM_ARCHIVE/their_evaluating_7f12aaa.py (their src/preprocessing/evaluating.py).
Output: metrics/sem2025_summary.json.
"""
import gzip
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ARCH = Path(os.environ.get("SEM_ARCHIVE", Path.home() / "nobackup" / "archive" / "raww_sem2025"))
OUT = ROOT / "metrics" / "sem2025_summary.json"
PTYPE = "Regular-Prompt"
LANGS = ["en", "ar", "de", "el", "es", "hi", "ro", "ru", "th", "tr", "vi", "zh"]
NONLATIN = ["ar", "el", "hi", "ru", "th", "zh"]
METRICS = ["f1", "f1_seg", "sa", "sa_seg", "sa_wseg"]
N_BOOT, SEED = 2000, 7

# Main models as in their Tables 4-5 (Gemma-2: the base checkpoint reproduces their numbers, the instruct one does not;
# kept as a robustness row). Published Regular-prompt HasAns F1 (Table 4 = English Questions, Table 5 = English Contexts)
# and NoAns F1 are cited facts from the paper, https://aclanthology.org/2025.starsem-1.8
MODELS = {"bloomz": "BLOOMZ-7B1", "aya23_8b": "Aya-23-8B", "aya101": "Aya-101",
          "gemma2_9b_base": "Gemma-2-9B", "mistral_nemo": "Mistral-Nemo-Instruct"}
ROBUSTNESS = {"gemma2_9b_it": "Gemma-2-9B-it"}
PUBLISHED = {"bloomz": {"eq": 42.33, "ec": 53.57}, "aya23_8b": {"eq": 58.98, "ec": 72.31},
             "aya101": {"eq": 67.86, "ec": 81.07}, "gemma2_9b_base": {"eq": 34.87, "ec": 61.07},
             "mistral_nemo": {"eq": 42.59, "ec": 44.84}}

UNSEG = re.compile(r"([฀-๿぀-ヿ㐀-鿿豈-﫿])")


def seg(text):
    return UNSEG.sub(r" \1 ", text)


HAN_RUN = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]+")
THAI_RUN = re.compile(r"[\u0e00-\u0e7f]+")


def wseg(text):
    """Word segmentation of Han runs (jieba) and Thai runs (PyThaiNLP newmm); other text unchanged."""
    import logging

    import jieba
    from pythainlp.tokenize import word_tokenize
    jieba.setLogLevel(logging.WARNING)
    text = HAN_RUN.sub(lambda m: " " + " ".join(jieba.lcut(m.group())) + " ", text)
    return THAI_RUN.sub(lambda m: " " + " ".join(t for t in word_tokenize(m.group(), engine="newmm") if t.strip()) + " ",
                        text)


def is_english(text):
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) / len(letters) > 0.8


def load_their_metric(path):
    spec = importlib.util.spec_from_file_location("their_evaluating", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.clean_output, mod.f1_score


def pairs():
    eq = [f"en_{lang}" for lang in LANGS]
    ec = [f"{lang}_en" for lang in LANGS]
    return eq, ec


def qlang_gold(gold, pair):
    """id -> parallel gold in the question's language of `pair` (file X_Y: question in X). en_X holds X's gold."""
    q = pair.split("_")[0]
    return {r["id"]: r["gold"] for r in gold[f"en_{q}"]}


def item_scores(raw, rows, q_gold, clean_output, f1_score):
    """Per answerable item, in `rows` order: dict of metric -> score (0-100) and the english/nonempty flags.
    `q_gold`: id -> parallel gold in the question's language (see qlang_gold)."""
    preds = clean_output([{"outputs": [raw[r["id"]]]} for r in rows])
    out = []
    for p, r in zip(preds, rows, strict=True):
        g, e = r["gold"], q_gold[r["id"]]
        nat = f1_score(p, g)
        out.append({"f1": 100 * nat, "f1_seg": 100 * f1_score(seg(p), seg(g)), "sa": 100 * max(nat, f1_score(p, e)),
                    "sa_seg": 100 * max(f1_score(seg(p), seg(g)), f1_score(seg(p), seg(e))),
                    "sa_wseg": 100 * max(f1_score(wseg(p), wseg(g)), f1_score(wseg(p), wseg(e))),
                    "nonempty": bool(p.strip()), "english": bool(p.strip()) and is_english(p)})
    return out


def summarize(model, gold, ids, clean_output, f1_score, preds_dir):
    eq, ec = pairs()
    allp = list(dict.fromkeys(eq + ec))
    S = {m: np.zeros((len(allp), len(ids))) for m in METRICS}
    eng = {}
    for k, pair in enumerate(allp):
        raw = json.load(open(preds_dir / model / f"{pair}.{PTYPE}.json"))
        rows = {r["id"]: r for r in gold[pair] if r["answerable"]}
        sc = item_scores(raw, [rows[i] for i in ids], qlang_gold(gold, pair), clean_output, f1_score)
        for m in METRICS:
            S[m][k] = [s[m] for s in sc]
        ne = [s for s in sc if s["nonempty"]]
        eng[pair] = 100 * sum(s["english"] for s in ne) / max(len(ne), 1)
    ieq, iec = [allp.index(p) for p in eq], [allp.index(p) for p in ec]
    n = len(ids)
    w = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=N_BOOT).T / n   # (items, draws)
    res = {"name": model}
    for m in METRICS:
        per_pair = S[m].mean(axis=1)
        boot = S[m] @ w                                     # (pairs, draws)
        geq, gec = per_pair[ieq].mean(), per_pair[iec].mean()
        bgap = boot[iec].mean(axis=0) - boot[ieq].mean(axis=0)
        res[m] = {"eq": float(geq), "ec": float(gec), "gap": float(gec - geq),
                  "gap_ci": [float(x) for x in np.percentile(bgap, [2.5, 97.5])],
                  "per_pair": {p: float(per_pair[i]) for i, p in enumerate(allp)}}
        res[m]["_boot_gap"] = bgap
    for m in ["f1_seg", "sa", "sa_seg", "sa_wseg"]:
        closed = 100 * (1 - res[m]["_boot_gap"] / res["f1"]["_boot_gap"])
        res[m]["pct_gap_closed"] = float(100 * (1 - res[m]["gap"] / res["f1"]["gap"]))
        res[m]["pct_gap_closed_ci"] = [float(x) for x in np.percentile(closed, [2.5, 97.5])]
    for m in METRICS:
        del res[m]["_boot_gap"]
    res["english_output_eq_nonlatin"] = float(np.mean([eng[f"en_{lang}"] for lang in NONLATIN]))
    res["english_output_by_pair"] = eng
    if model in PUBLISHED:
        pub = PUBLISHED[model]
        res["published"] = {**pub, "gap": pub["ec"] - pub["eq"]}
        res["diff_vs_published"] = {"eq": res["f1"]["eq"] - pub["eq"], "ec": res["f1"]["ec"] - pub["ec"],
                                    "gap": res["f1"]["gap"] - (pub["ec"] - pub["eq"])}
    return res


def main():
    clean_output, f1_score = load_their_metric(ARCH / "their_evaluating_7f12aaa.py")
    gold = json.load(gzip.open(ARCH / "gold.json.gz", "rt", encoding="utf-8"))
    ids = sorted(r["id"] for r in gold["en_en"] if r["answerable"])
    for p in gold:
        assert sorted(r["id"] for r in gold[p] if r["answerable"]) == ids, f"answerable ids differ in {p}"
    out = {"n_answerable_per_direction": len(ids), "n_langs": len(LANGS), "prompt": PTYPE,
           "n_boot": N_BOOT, "models": {}, "robustness": {}}
    for group, models in [("models", MODELS), ("robustness", ROBUSTNESS)]:
        for m, label in models.items():
            out[group][m] = {"label": label, **summarize(m, gold, ids, clean_output, f1_score, ARCH / "preds")}
            r = out[group][m]
            print(f"{label:22s} EQ/EC {r['f1']['eq']:5.1f}/{r['f1']['ec']:5.1f}  gap F1 {r['f1']['gap']:+5.1f} "
                  f"SA {r['sa']['gap']:+5.1f} SA+seg {r['sa_seg']['gap']:+5.1f} {r['sa_seg']['gap_ci']}  "
                  f"Eng {r['english_output_eq_nonlatin']:.0f}%", file=sys.stderr)
    main_models = out["models"].values()
    out["max_abs_gap_diff_vs_published"] = max(abs(r["diff_vs_published"]["gap"]) for r in main_models)
    out["max_abs_level_diff_vs_published"] = max(abs(r["diff_vs_published"][k]) for r in main_models for k in ["eq", "ec"])
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
