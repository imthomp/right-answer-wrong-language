"""Chance baseline for script-aware credit (neutral review): how much of the SA gain is just a second
reference to overlap with?

SA F1 = max(native F1, F1 against the parallel reference in the other language). Taking the max over two
references can raise scores even for wrong answers. Here the second reference is replaced by the parallel
reference of a DIFFERENT item (a fixed random derangement within each language, the same for every model),
so any gain over native F1 is chance overlap. Real gain minus chance gain is what matching the right
parallel answer buys.

harness  forward MLQA (English question, ar/zh/hi passage), one run per model as in the main study:
         mean gain under real and chance credit, Kendall tau and models moving MOVE_THRESH+ places
NIAH     Llama-3.1-8B base and en-SFT (seeded standard runs): Latin/non-Latin gap and the share of the
         native gap removed under real and chance English credit
Writes metrics/chance_baseline.json.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # raww package  # noqa: E401,E702
import json
import re
import string
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
from scale_analysis import configs, load_samples, RES, MOVE_THRESH  # noqa: E402
from raww.qa_utils import f1_score as qa_f1  # noqa: E402

SEED = 2026
NONLATIN_H = ["ar", "zh", "hi"]
NONLATIN_N, LATIN_N = ["ar", "zh", "hi", "th"], ["de", "es"]


def derangement(n, rng):
    while True:
        p = rng.permutation(n)
        if not (p == np.arange(n)).any():
            return p


# ---------------------------------------------------------------- native F1 (same definitions as generate_macros_v2.py)
ARTICLES = {"en": r"\b(a|an|the)\b", "es": r"\b(un|una|unos|unas|el|la|los|las)\b",
            "de": r"\b(ein|eine|einen|einem|eines|einer|der|die|das|den|dem|des)\b", "ar": r"\sال^|ال"}
PUNCT = set(string.punctuation)


def norm_official(text, lang):
    text = "".join(ch for ch in text.lower() if ch not in PUNCT and not unicodedata.category(ch).startswith("P"))
    if lang in ARTICLES:
        text = re.sub(ARTICLES[lang], " ", text)
    return " ".join(text.split())


def segment(text, lang):
    if lang == "th":
        from pythainlp.tokenize import word_tokenize
        return [t for t in word_tokenize(text, engine="newmm") if t.strip()]
    if lang != "zh":
        return text.split()
    out, buf = [], ""
    for ch in text:
        if re.match(r"[一-龥]", ch):
            out += buf.split(); buf = ""; out.append(ch)
        else:
            buf += ch
    return out + buf.split()


def nat_f1(pred, gold, lang):
    p, g = segment(norm_official(pred, lang), lang), segment(norm_official(gold, lang), lang)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 200 * pr * rc / (pr + rc)


# ---------------------------------------------------------------- harness
def harness():
    from lm_eval.tasks.mlqa.utils import f1_score
    cfg = configs()
    names = [n for n, r in cfg.items() if r["chat"] or r["kind"] == "base"]
    rng = np.random.default_rng(SEED)
    perms, std, real, chance = {}, {}, {}, {}
    for n in names:
        s_, r_, c_ = [], [], []
        for lang in NONLATIN_H:
            s = load_samples(RES / f"mlqa_sa_{n}", f"mlqa_sa_{lang}_en")
            if lang not in perms:
                perms[lang] = derangement(len(s), rng)
            alts = [x["doc"]["alt_answers"] for x in s]
            f1 = np.array([x["f1"] for x in s], float)
            sa = np.array([x["f1_sa"] for x in s], float)
            ch = []
            for i, x in enumerate(s):
                r = x["filtered_resps"][0]
                pred = (r if isinstance(r, str) else r[0]).strip()
                alt = alts[perms[lang][i]]
                ch.append(max(f1[i], max((f1_score(pred, g, "en") for g in alt), default=0)))
            s_.append(100 * f1.mean()); r_.append(100 * sa.mean()); c_.append(100 * np.mean(ch))
        std[n], real[n], chance[n] = np.mean(s_), np.mean(r_), np.mean(c_)
    a = np.array([std[n] for n in names]); b = np.array([real[n] for n in names]); c = np.array([chance[n] for n in names])
    moved = lambda x, y: int((np.abs(stats.rankdata(-x) - stats.rankdata(-y)) >= MOVE_THRESH).sum())
    return {"n_models": len(names), "gain_real": float((b - a).mean()), "gain_chance": float((c - a).mean()),
            "max_gain_chance": float((c - a).max()),
            "tau_real": float(stats.kendalltau(a, b)[0]), "moved_real": moved(a, b),
            "tau_chance": float(stats.kendalltau(a, c)[0]), "moved_chance": moved(a, c)}


# ---------------------------------------------------------------- NIAH
def niah():
    from datasets import load_from_disk
    xq = {l: load_from_disk(str(ROOT / "data" / "xquad" / l)) for l in NONLATIN_N + LATIN_N + ["en"]}
    en_gold = [a["text"] for a in xq["en"]["answers"]]
    out = {}
    for sysname, f in [("llama_base", "preds_phaseQ_base_standard.json"), ("llama_en_sft", "preds_phaseQ_en_sft_standard.json")]:
        rows = json.load(open(ROOT / "metrics" / f))["results"]
        pool = sorted({r["idx"] for r in rows})
        rng = np.random.default_rng(SEED)
        perm = dict(zip(pool, np.array(pool)[derangement(len(pool), rng)]))
        by = {}
        for l in NONLATIN_N + LATIN_N:
            rs = [r for r in rows if r["lang"] == l]
            nat = np.array([max(nat_f1(r["pred"], g, l) for g in xq[l][r["idx"]]["answers"]["text"]) for r in rs])
            en_r = np.array([max(qa_f1(r["pred"], g) for g in en_gold[r["idx"]]) for r in rs])
            en_c = np.array([max(qa_f1(r["pred"], g) for g in en_gold[perm[r["idx"]]]) for r in rs])
            by[l] = {"nat": nat.mean(), "real": np.maximum(nat, en_r).mean(), "chance": np.maximum(nat, en_c).mean()}
        g = lambda k: np.mean([by[l][k] for l in LATIN_N]) - np.mean([by[l][k] for l in NONLATIN_N])
        gn = g("nat")
        out[sysname] = {"gap_native": float(gn), "gap_real": float(g("real")), "gap_chance": float(g("chance")),
                        "share_removed_real": float(100 * (1 - g("real") / gn)),
                        "share_removed_chance": float(100 * (1 - g("chance") / gn))}
    return out


def main():
    out = {"harness": harness(), "niah": niah(), "seed": SEED}
    json.dump(out, open(ROOT / "metrics" / "chance_baseline.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
