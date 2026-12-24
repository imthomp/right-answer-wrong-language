"""SSOT for paper v2 ("Right Answer, Wrong Script").

Every number in latex/main.tex is computed here from raw per-example prediction files
(metrics/preds_phase{Q,R,S}_*.json) and the XQuAD splits, then written to
latex/macros_v2.json (value + source + description) and latex/macros_v2.tex.

Metrics (per example, aggregated per model-condition x language):
  std  — SQuAD token F1 against the haystack-language gold (the standard metric)
  sa   — script-aware F1: max(native F1 with char tokens for zh/th, word F1 vs parallel
         XQuAD-English gold)
  eng  — prediction is English-script output (>80% of letters ASCII)
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # raww package  # noqa: E401,E702

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from datasets import load_from_disk
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from raww.qa_utils import f1_score, normalize_answer  # noqa: E402

M = ROOT / "metrics"
OUT = ROOT / "latex"
LANGS = ["ar", "zh", "hi", "th", "de", "es"]
NONLATIN = ["ar", "zh", "hi", "th"]
LATIN = ["de", "es"]
CHAR_LANGS = {"zh", "th"}
N_BOOT = 2000
RNG = np.random.default_rng(0)

XQ = {l: load_from_disk(str(ROOT / f"data/xquad/{l}")) for l in LANGS + ["en"]}

# condition key -> prediction file (all seeded per cell)
FILES = {
    ("llama", "base"):          "preds_phaseQ_base_standard.json",
    ("llama", "en_sft"):        "preds_phaseQ_en_sft_standard.json",
    ("llama", "base_absent"):   "preds_phaseQ_base_needle_absent.json",
    ("llama", "en_sft_absent"): "preds_phaseQ_en_sft_needle_absent.json",
    ("llama", "base_instr"):    "preds_phaseQ_base_instruct.json",
    ("llama", "en_sft_instr"):  "preds_phaseQ_en_sft_instruct.json",
    ("llama", "base_demo"):     "preds_phaseR_base_demo.json",
    ("llama", "en_sft_demo"):   "preds_phaseR_en_sft_demo.json",
    # Instruct runs from phaseU (phaseR's chat prompts carried a duplicate BOS token)
    ("llama", "inst"):          "preds_phaseU_llama_inst_standard.json",
    ("llama", "inst_lang"):     "preds_phaseU_llama_inst_lang.json",
    ("llama", "inst_absent"):   "preds_phaseU_llama_inst_needle_absent.json",
    ("llama", "base_bf"):       "preds_phaseU_llama_base_bf16.json",
    ("llama", "en_sft_bf"):     "preds_phaseU_llama_en_sft_bf16.json",
    ("llama", "ar_sft"):        "preds_phaseS_llama_ar_sft.json",
    ("llama", "zh_sft"):        "preds_phaseS_llama_zh_sft.json",
    ("llama", "hi_sft"):        "preds_phaseS_llama_hi_sft.json",
    ("llama", "th_sft"):        "preds_phaseS_llama_th_sft.json",
    ("llama", "de_sft"):        "preds_phaseS_llama_de_sft.json",
    ("llama", "en_matched"):    "preds_phaseS_llama_en_matched.json",
}
for mdl in ["gemma", "mistral"]:
    for cond in ["base", "en_sft", "ar_sft", "zh_sft", "en_matched", "base_demo", "en_sft_demo"]:
        FILES[(mdl, cond)] = f"preds_phaseS_{mdl}_{cond}.json"
    FILES[(mdl, "base_absent")] = f"preds_phaseS_{mdl}_base_needle_absent.json"
    FILES[(mdl, "en_sft_absent")] = f"preds_phaseS_{mdl}_en_sft_needle_absent.json"
# training-seed replicates (phaseAA): seeds 1 and 2 of en-SFT, matched English, ar-SFT and zh-SFT
# (the keys above are seed 42); macro-safe seed names
SEED_NAME = {1: "SOne", 2: "STwo"}
for mdl in ["llama", "gemma", "mistral"]:
    for cond in ["en_sft", "en_matched", "ar_sft", "zh_sft"]:
        for sd in SEED_NAME:
            # Mistral: trained in the pre-2026-08 library stack (phaseAC); the current stack gives
            # degenerate Mistral en-SFT/ar-SFT adapters even with seed 42 (phaseAB)
            phase = "phaseAC" if mdl == "mistral" else "phaseAA"
            FILES[(mdl, f"{cond}_{SEED_NAME[sd].lower()}")] = f"preds_{phase}_{mdl}_{cond}_s{sd}.json"
for cond in ["en_sft", "ar_sft"]:   # phaseAC validation: seed 42 retrained in the legacy stack
    FILES[("mistral", f"{cond}_legacy")] = f"preds_phaseAC_mistral_{cond}_s42.json"
# current instruction-tuned models (macro-safe keys: no digits)
INSTRUCT = {"qwen": "qwen25_inst", "qwenthree": "qwen3", "gemmatwo": "gemma2_inst",
            "mistralinst": "mistral_inst", "aya": "aya"}
INSTRUCT_NAME = {"llama": "Llama-3.1-8B-Instruct", "qwen": "Qwen2.5-7B-Instruct", "qwenthree": "Qwen3-8B",
                 "gemmatwo": "Gemma-2-9B-it", "mistralinst": "Mistral-7B-Instruct-v0.3", "aya": "Aya-Expanse-8B"}
for key, run in INSTRUCT.items():
    FILES[(key, "inst")] = f"preds_phaseU_{run}_standard.json"
    FILES[(key, "inst_absent")] = f"preds_phaseU_{run}_needle_absent.json"
# phaseX: question in the haystack's language (paired with the English-question runs above)
QSAME = {("llama", "base"): "llama_base", ("llama", "en_sft"): "llama_en_sft", ("llama", "inst"): "llama_inst",
         ("qwen", "inst"): "qwen25_inst", ("gemmatwo", "inst"): "gemma2_inst", ("mistralinst", "inst"): "mistral_inst"}
for (mdl, cond), run in QSAME.items():
    FILES[(mdl, f"{cond}_qsame")] = f"preds_phaseX_{run}_qsame.json"
# phaseX: larger models
# phaseZ: held-out-content adapters (no needle paragraphs in training) and the topic-cue control
FILES[("llama", "ar_sft_ho")] = "preds_phaseZ_llama_ar_sft_heldout.json"
FILES[("llama", "zh_sft_ho")] = "preds_phaseZ_llama_zh_sft_heldout.json"
FILES[("llama", "en_matched_ho")] = "preds_phaseZ_llama_en_matched_heldout.json"
# phaseAD: held-out-content adapters for Gemma and Mistral (one library environment per family)
for _m in ["gemma", "mistral"]:
    for _c in ["ar_sft", "zh_sft", "en_matched"]:
        FILES[(_m, f"{_c}_ho")] = f"preds_phaseAD_{_m}_{_c}_heldout.json"
# phaseAE: needle-absent floors of the transfer adapters (original seed-42 adapters)
for _m in ["llama", "gemma", "mistral"]:
    for _c in ["en_matched", "ar_sft", "zh_sft"]:
        FILES[(_m, f"{_c}_absent")] = f"preds_phaseAE_{_m}_{_c}_needle_absent.json"
FILES[("llama", "en_sft_small")] = "preds_phaseZ_llama_en_sft_n990.json"
FILES[("llama", "base_cue")] = "preds_phaseZ_llama_base_cue.json"
FILES[("llama", "en_sft_cue")] = "preds_phaseZ_llama_en_sft_cue.json"
FILES[("qwenbig", "inst")] = "preds_phaseX_qwen32_inst_standard.json"
FILES[("qwenbig", "inst_absent")] = "preds_phaseX_qwen32_inst_needle_absent.json"
FILES[("llamabig", "base")] = "preds_phaseX_llama70_base_standard.json"
SMALL_INSTRUCT_N = len(INSTRUCT_NAME)
INSTRUCT_NAME.update({"qwenbig": "Qwen2.5-32B-Instruct", "llamabig": "Llama-3-70B"})

# dev only: V2_MODELS=llama restricts to finished models and writes to tmp/v2_partial (gitignored), never to latex/
ALL_MODELS = sorted({k[0] for k in FILES})
ACTIVE = os.environ.get("V2_MODELS", ",".join(ALL_MODELS)).split(",")
PARTIAL = set(ACTIVE) != set(ALL_MODELS)
FILES = {k: v for k, v in FILES.items() if k[0] in ACTIVE}
if PARTIAL:
    OUT = M = ROOT / "tmp" / "v2_partial"
    OUT.mkdir(parents=True, exist_ok=True)
    M_IN = ROOT / "metrics"
else:
    M_IN = M

macros = {}


def camel(s):
    return "".join(p.capitalize() for p in re.split(r"[_\-]", s))


def add(name, value, source, desc):
    assert not re.search(r"\d", name), f"macro name has a digit: {name}"
    assert name not in macros, f"duplicate macro {name}"
    if re.fullmatch(r"[+-]?\d+(\.\d+)?", value) and value.startswith("-"):
        value = r"\ensuremath{-}" + value[1:]
    macros[name] = {"value": value, "source": source, "desc": desc}


def f1(x):
    return f"{x:.1f}"


# --------------------------------------------------------------------------- scoring
def char_f1(pred, gold):
    p = [c for c in normalize_answer(pred) if not c.isspace()]
    g = [c for c in normalize_answer(gold) if not c.isspace()]
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 200 * pr * rc / (pr + rc)


import unicodedata

# MLQA official evaluation (mlqa_evaluation_v1.py): Unicode punctuation removed, per-language
# articles removed, whitespace tokens except character tokens for Chinese (Thai: same, no spaces).
ARTICLES = {"en": r"\b(a|an|the)\b", "es": r"\b(un|una|unos|unas|el|la|los|las)\b",
            "vi": r"\b(của|là|cái|chiếc|những)\b",
            "de": r"\b(ein|eine|einen|einem|eines|einer|der|die|das|den|dem|des)\b",
            "ar": r"\sال^|ال"}


import string as _string
PUNCT = set(_string.punctuation)   # official: string.punctuation plus Unicode category P
SEG_RANGE = {"zh": r"[\u4e00-\u9fa5]"}     # official mixed segmentation for Chinese
# Thai (not in MLQA) is segmented into words with PyThaiNLP's newmm tokenizer. Thai characters are
# letters, not morphemes: character overlap gives ~20 F1 between unrelated Thai answers.
from pythainlp.tokenize import word_tokenize as _thai_words  # noqa: E402
THAI_ENGINE = "newmm"   # robustness section below re-scores Thai with "longest"


def norm_official(text, lang):
    text = "".join(ch for ch in text.lower()
                   if ch not in PUNCT and not unicodedata.category(ch).startswith("P"))
    if lang in ARTICLES:
        text = re.sub(ARTICLES[lang], " ", text)
    return " ".join(text.split())


def segment(text, lang):
    """Official MLQA mixed segmentation: each CJK character is a token; other runs (digits, Latin)
    are whitespace-tokenized as usual. Thai: newmm word segmentation."""
    if lang == "th" and THAI_ENGINE != "char":
        return [t for t in _thai_words(text, engine=THAI_ENGINE) if t.strip()]
    # robustness only: THAI_ENGINE == "char" treats each Thai character as a token (an earlier draft's method)
    rng = r"[\u0e00-\u0e7f]" if lang == "th" else SEG_RANGE.get(lang)
    if rng is None:
        return text.split()
    out, buf = [], ""
    for ch in text:
        if re.match(rng, ch):
            out += buf.split()
            buf = ""
            out.append(ch)
        else:
            buf += ch
    return out + buf.split()


def nat_f1(pred, gold, lang):
    """Native-gold F1 with official MLQA normalization and mixed segmentation."""
    p, g = segment(norm_official(pred, lang), lang), segment(norm_official(gold, lang), lang)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 200 * pr * rc / (pr + rc)


THRESH = 50 - 1e-6   # F1 >= 50 with tolerance for float ties exactly at 50


def is_english(pred):
    letters = [c for c in pred if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) / len(letters) > 0.8


TRANS = json.load(open(ROOT / "metrics" / "v2_translated_preds.json"))


def to_english(lang, pred):
    """MLNeedle-style: English-script non-Latin predictions kept, everything else NLLB-translated."""
    if not pred.strip() or (lang not in ("de", "es", "vi") and is_english(pred)):
        return pred
    return TRANS[f"{lang}\t{pred}"]


def contains(pred, gold):
    g = normalize_answer(gold)
    return bool(g) and g in normalize_answer(pred)


NO_TRANS_PREFIX = ("preds_phaseX_", "preds_phaseZ_", "preds_phaseAA_", "preds_phaseAC_", "preds_phaseAD_", "preds_phaseAE_")   # not NLLB-translated; tr/trc are NaN, never reported


def score_file(fname):
    """Return {lang: dict of per-example arrays} keyed by (length, depth, idx) order."""
    rows = json.load(open(M_IN / fname))["results"]
    translated = not fname.startswith(NO_TRANS_PREFIX)
    out = {}
    for lang in LANGS:
        rs = [r for r in rows if r["lang"] == lang]
        assert rs, f"{fname}: no rows for {lang}"
        std, sa, eng, eng_f1, keys, tr, trc, natl, cl = [], [], [], [], [], [], [], [], []
        for r in rs:
            gold = XQ[lang][r["idx"]]["answers"]["text"]
            en_gold = XQ["en"][r["idx"]]["answers"]["text"]
            s = max(f1_score(r["pred"], g) for g in gold)
            assert abs(s - r["F1 Score"]) < 1e-6, f"{fname}: stored F1 mismatch at idx {r['idx']}"
            nat = max(nat_f1(r["pred"], g, lang) for g in gold)
            e = max(f1_score(r["pred"], g) for g in en_gold)
            natl.append(nat)
            cl.append(PARA[r["idx"]])
            std.append(s)
            sa.append(max(nat, e))
            eng.append(is_english(r["pred"]))
            eng_f1.append(e)
            keys.append((r["Context Length"], r["Depth (%)"], r["idx"]))
            if translated:
                t = to_english(lang, r["pred"])
                tr.append(max(nat, max(f1_score(t, g) for g in en_gold)))
                trc.append(100.0 * (any(contains(r["pred"], g) for g in gold)
                                    or any(contains(t, g) for g in en_gold)))
            else:
                tr.append(np.nan)
                trc.append(np.nan)
        out[lang] = {"std": np.array(std), "sa": np.array(sa), "eng": np.array(eng, float),
                     "eng_f1": np.array(eng_f1), "keys": keys, "rows": rs,
                     "tr": np.array(tr), "trc": np.array(trc), "nat": np.array(natl),
                     "cl": np.array(cl)}
    return out


PARA = {i: c for i, c in enumerate(XQ["en"]["context"])}   # cluster id = needle paragraph
S = {}
for key, fname in FILES.items():
    S[key] = score_file(fname)
    S[key]["_file"] = fname


def mean(key, lang, metric):
    return float(S[key][lang][metric].mean())


# per-condition means for the figure script (same numbers the macros use)
json.dump({f"{m}|{c}": {l: {met: mean((m, c), l, met) for met in ["std", "sa", "eng"]} for l in LANGS}
           for (m, c) in FILES}, open(M / "v2_summary.json", "w"), indent=1)


def group_mean(key, langs, metric):
    return float(np.mean([mean(key, l, metric) for l in langs]))


def cluster_boot(diffs, clusters):
    """95% CI of the mean difference, resampling needle paragraphs (not examples) with replacement:
    needles reuse 200 XQuAD items from a few dozen paragraphs across cells and languages."""
    d, c = np.concatenate(diffs), np.concatenate(clusters)
    ids = np.unique(c)
    sums = np.array([d[c == i].sum() for i in ids])
    cnts = np.array([(c == i).sum() for i in ids])
    boots = []
    for _ in range(N_BOOT):
        pick = RNG.integers(0, len(ids), len(ids))
        boots.append(sums[pick].sum() / cnts[pick].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def paired_ci(key_a, key_b, langs, metric):
    """Paragraph-clustered bootstrap CI of mean(b - a); requires identical example keys."""
    diffs, cls = [], []
    for l in langs:
        a, b = S[key_a][l], S[key_b][l]
        assert a["keys"] == b["keys"], f"unpaired examples: {key_a} vs {key_b} on {l}"
        diffs.append(b[metric] - a[metric])
        cls.append(a["cl"])
    return cluster_boot(diffs, cls)


def src(*keys):
    return " ; ".join(S[k]["_file"] for k in keys)


# --------------------------------------------------------------------------- per-cell macros
for (mdl, cond) in FILES:
    for lang in LANGS:
        base = f"{camel(mdl)}{camel(cond)}{camel(lang)}"
        add(f"{base}Std", f1(mean((mdl, cond), lang, "std")), src((mdl, cond)),
            f"{mdl} {cond} standard F1 on {lang}")
        add(f"{base}Sa", f1(mean((mdl, cond), lang, "sa")), src((mdl, cond)),
            f"{mdl} {cond} script-aware F1 on {lang}")
        add(f"{base}Eng", f"{100 * mean((mdl, cond), lang, 'eng'):.0f}", src((mdl, cond)),
            f"{mdl} {cond} % English-script outputs on {lang}")
    for grp, langs in [("NonLatin", NONLATIN), ("Latin", LATIN)]:
        base = f"{camel(mdl)}{camel(cond)}{grp}"
        for metric in ["std", "sa"]:
            add(f"{base}{camel(metric)}", f1(group_mean((mdl, cond), langs, metric)), src((mdl, cond)),
                f"{mdl} {cond} mean {metric} F1 over {grp} languages")
        add(f"{base}Eng", f"{100 * group_mean((mdl, cond), langs, 'eng'):.0f}", src((mdl, cond)),
            f"{mdl} {cond} mean % English outputs over {grp} languages")

# --------------------------------------------------------------------------- the apparent gap
for mdl in [m for m in ["llama", "gemma", "mistral"] if m in ACTIVE]:
    for cond in ["base", "en_sft"]:
        k = (mdl, cond)
        g_std = group_mean(k, LATIN, "std") - group_mean(k, NONLATIN, "std")
        g_sa = group_mean(k, LATIN, "sa") - group_mean(k, NONLATIN, "sa")
        base = f"{camel(mdl)}{camel(cond)}"
        add(f"{base}GapStd", f1(g_std), src(k), f"{mdl} {cond}: Latin minus non-Latin, standard F1")
        add(f"{base}GapSa", f1(g_sa), src(k), f"{mdl} {cond}: Latin minus non-Latin, script-aware F1")
        add(f"{base}GapClosedPct", f"{100 * (1 - g_sa / g_std):.0f}", src(k),
            f"{mdl} {cond}: % of the standard-F1 script gap removed by script-aware scoring")

# failures that are correct English answers (Llama en-SFT, non-Latin)
k = ("llama", "en_sft")
fail = np.concatenate([S[k][l]["std"] == 0 for l in NONLATIN])
eng = np.concatenate([S[k][l]["eng"] == 1 for l in NONLATIN])
correct_en = np.concatenate([S[k][l]["eng_f1"] >= THRESH for l in NONLATIN])
add("FailEnglishPct", f"{100 * (eng & fail).sum() / fail.sum():.0f}", src(k),
    "Llama en-SFT: % of zero-F1 non-Latin predictions that are English-script")
add("FailCorrectEnglishPct", f"{100 * (eng & fail & correct_en).sum() / fail.sum():.0f}", src(k),
    "Llama en-SFT: % of zero-F1 non-Latin predictions that are English with F1>=50 vs English gold")
add("FailNonLatinN", f"{int(fail.sum())}", src(k), "Llama en-SFT: number of zero-F1 non-Latin predictions")
add("FailCorrectAmongEnglishPct", f"{100 * (eng & fail & correct_en).sum() / (eng & fail).sum():.0f}", src(k),
    "Llama en-SFT: % of zero-F1 English-script non-Latin predictions with F1>=50 vs English gold")

# --------------------------------------------------------------------------- reading vs remembering
for mdl, conds in [("llama", [("base", "base_absent"), ("en_sft", "en_sft_absent"), ("inst", "inst_absent")]),
                   ("gemma", [("base", "base_absent"), ("en_sft", "en_sft_absent")]),
                   ("mistral", [("base", "base_absent"), ("en_sft", "en_sft_absent")])]:
    if mdl not in ACTIVE:
        continue
    for cond, absent in conds:
        with_k, abs_k = (mdl, cond), (mdl, absent)
        base = f"{camel(mdl)}{camel(cond)}"
        contrib = {l: mean(with_k, l, "sa") - mean(abs_k, l, "sa") for l in LANGS}
        for l in LANGS:
            add(f"{base}Contrib{camel(l)}", f1(contrib[l]), src(with_k, abs_k),
                f"{mdl} {cond}: needle contribution (script-aware with needle minus needle-absent) on {l}")
        nl = np.mean([contrib[l] for l in NONLATIN])
        la = np.mean([contrib[l] for l in LATIN])
        add(f"{base}ContribNonLatin", f1(nl), src(with_k, abs_k), f"{mdl} {cond}: mean needle contribution, non-Latin")
        add(f"{base}ContribLatin", f1(la), src(with_k, abs_k), f"{mdl} {cond}: mean needle contribution, Latin")
        add(f"{base}ContribGap", f1(la - nl), src(with_k, abs_k),
            f"{mdl} {cond}: residual script gap in needle contribution (Latin minus non-Latin)")
        floors = [mean(abs_k, l, "sa") for l in LANGS]
        add(f"{base}FloorMin", f1(min(floors)), src(abs_k), f"{mdl} {cond}: min needle-absent script-aware F1")
        add(f"{base}FloorMax", f1(max(floors)), src(abs_k), f"{mdl} {cond}: max needle-absent script-aware F1")

# --------------------------------------------------------------------------- fine-tuning "transfer"
def transfer_cells(mdl, adapters):
    xs, ys, zs, labels = [], [], [], []
    ref = (mdl, "en_sft")
    for a in adapters:
        for l in NONLATIN:
            if a == f"{l}_sft":
                continue
            k = (mdl, a)
            xs.append(100 * (mean(ref, l, "eng") - mean(k, l, "eng")))
            ys.append(mean(k, l, "std") - mean(ref, l, "std"))
            zs.append(mean(k, l, "sa") - mean(ref, l, "sa"))
            labels.append((a, l))
    return np.array(xs), np.array(ys), np.array(zs), labels


TRANSFER = {
    "llama": ["ar_sft", "zh_sft", "hi_sft", "th_sft", "de_sft"],
    "gemma": ["ar_sft", "zh_sft"],
    "mistral": ["ar_sft", "zh_sft"],
}
for mdl, adapters in TRANSFER.items():
    if mdl not in ACTIVE:
        continue
    xs, ys, zs, labels = transfer_cells(mdl, adapters)
    s = src(*[(mdl, a) for a in adapters], (mdl, "en_sft"))
    base = f"{camel(mdl)}Transfer"
    add(f"{base}N", f"{len(xs)}", s, f"{mdl}: number of off-diagonal non-Latin transfer cells")
    add(f"{base}MeanStdGain", f"{ys.mean():+.1f}", s, f"{mdl}: mean standard-F1 gain over en-SFT, off-diagonal")
    add(f"{base}MeanSaGain", f"{zs.mean():+.1f}", s, f"{mdl}: mean script-aware-F1 gain over en-SFT, off-diagonal")
    add(f"{base}PosStdCells", f"{int((ys > 0).sum())}", s, f"{mdl}: off-diagonal cells with positive standard gain")
    add(f"{base}PosSaCells", f"{int((zs > 0).sum())}", s, f"{mdl}: off-diagonal cells with positive script-aware gain")
    if len(xs) >= 6:
        r, p = stats.pearsonr(xs, ys)
        add(f"{base}CorrR", f"{r:.2f}", s, f"{mdl}: Pearson r(drop in English output, standard-F1 gain)")
        mant, ex = f"{p:.1e}".split("e")
        add(f"{base}CorrP", rf"\ensuremath{{{mant}\times10^{{{int(ex)}}}}}" if p < 1e-3 else f"{p:.3f}", s, f"{mdl}: p-value of that correlation")
        rho, _ = stats.spearmanr(xs, ys)
        add(f"{base}CorrRho", f"{rho:.2f}", s, f"{mdl}: Spearman rho of the same cells")
        keep = np.array([a != "de_sft" for a, _ in labels])
        if keep.sum() >= 6 and not keep.all():
            r2, _ = stats.pearsonr(xs[keep], ys[keep])
            add(f"{base}CorrRNoDe", f"{r2:.2f}", s, f"{mdl}: Pearson r without the German adapter")
            add(f"{base}NNoDe", f"{int(keep.sum())}", s, f"{mdl}: cells without the German adapter")
    for a in adapters:
        sel = [i for i, (ad, _) in enumerate(labels) if ad == a]
        add(f"{camel(mdl)}{camel(a)}OffDiagStdGain", f"{ys[sel].mean():+.1f}", s,
            f"{mdl} {a}: mean standard-F1 gain over en-SFT on non-Latin languages it was not trained on")
        add(f"{camel(mdl)}{camel(a)}OffDiagSaGain", f"{zs[sel].mean():+.1f}", s,
            f"{mdl} {a}: mean script-aware-F1 gain over en-SFT on non-Latin languages it was not trained on")
    # figure also plots the matched en-SFT control cells (not part of the statistics above)
    fx, fy, fz, fl = transfer_cells(mdl, adapters + ["en_matched"])
    json.dump({"x_eng_drop_pts": fx.tolist(), "y_std_gain": fy.tolist(), "z_sa_gain": fz.tolist(),
               "cells": fl}, open(M / f"v2_transfer_cells_{mdl}.json", "w"), indent=1)
    if mdl == "llama":
        # ar/zh-only, for comparison with Gemma/Mistral (which have only ar/zh adapters)
        _, ay, az, _ = transfer_cells(mdl, ["ar_sft", "zh_sft"])
        add("LlamaTransferArZhStdGain", f"{ay.mean():+.1f}", s, "llama ar/zh-SFT mean off-diagonal standard gain")
        add("LlamaTransferArZhSaGain", f"{az.mean():+.1f}", s, "llama ar/zh-SFT mean off-diagonal script-aware gain")
        add("LlamaEnMatchedGainSa", f"{group_mean(('llama','en_matched'), NONLATIN, 'sa') - group_mean(('llama','en_sft'), NONLATIN, 'sa'):+.1f}",
            src(("llama", "en_matched"), ("llama", "en_sft")), "llama: matched en-SFT minus en-SFT, mean SA over non-Latin")

# German control vs non-Latin adapters (Llama, standard F1 on non-Latin targets, off-diagonal mean)
de_std = np.mean([mean(("llama", "de_sft"), l, "std") for l in NONLATIN])
nl_std = np.mean([mean(("llama", a), l, "std") for a in ["ar_sft", "zh_sft", "th_sft"]
                  for l in NONLATIN if a != f"{l}_sft"])
add("DeSftNonLatinStd", f1(de_std), src(("llama", "de_sft")), "Llama de-SFT mean standard F1 over non-Latin targets")
add("ArZhThSftOffDiagStd", f1(nl_std), src(*[("llama", a) for a in ["ar_sft", "zh_sft", "th_sft"]]),
    "Llama ar/zh/th-SFT mean standard F1 on non-Latin targets they were not trained on")

# --------------------------------------------------------------------------- training-free fixes (paired CIs)
FIX_PAIRS = [
    ("llama", "base", "base_demo"), ("llama", "en_sft", "en_sft_demo"),
    ("llama", "base", "base_instr"), ("llama", "en_sft", "en_sft_instr"),
    ("llama", "inst", "inst_lang"),
    ("gemma", "base", "base_demo"), ("gemma", "en_sft", "en_sft_demo"),
    ("mistral", "base", "base_demo"), ("mistral", "en_sft", "en_sft_demo"),
]
for mdl, a, b in FIX_PAIRS:
    if mdl not in ACTIVE:
        continue
    for metric in ["std", "sa"]:
        d, lo, hi = paired_ci((mdl, a), (mdl, b), NONLATIN, metric)
        base = f"{camel(mdl)}{camel(b)}Vs{camel(a)}{camel(metric)}"
        s = src((mdl, a), (mdl, b))
        add(f"{base}Delta", f"{d:+.1f}", s, f"{mdl}: {b} minus {a}, {metric} F1, non-Latin, paired")
        add(f"{base}Lo", f"{lo:+.1f}", s, f"{mdl}: {b} minus {a}, {metric}: 95% bootstrap CI low")
        add(f"{base}Hi", f"{hi:+.1f}", s, f"{mdl}: {b} minus {a}, {metric}: 95% bootstrap CI high")

# best off-diagonal adapter per non-Latin target (Llama), for the fixes table
for l in NONLATIN:
    best = max((mean(("llama", a), l, "std"), a) for a in TRANSFER["llama"] if a != f"{l}_sft")
    add(f"LlamaBestTransfer{camel(l)}Std", f1(best[0]), src(("llama", best[1])),
        f"Llama best off-diagonal adapter ({best[1]}) standard F1 on {l}")
    add(f"LlamaBestTransfer{camel(l)}Name", best[1].replace("_sft", "-SFT").replace("en_matched", "en-matched"),
        src(("llama", best[1])), f"name of best off-diagonal adapter on {l}")
best_nl = np.mean([float(macros[f"LlamaBestTransfer{camel(l)}Std"]["value"]) for l in NONLATIN])
add("LlamaBestTransferNonLatinStd", f1(best_nl), "derived: LlamaBestTransfer*Std",
    "mean over non-Latin targets of the best off-diagonal adapter's standard F1")

# --------------------------------------------------------------------------- setup counts
add("InstSmallN", f"{SMALL_INSTRUCT_N}", "INSTRUCT_NAME", "number of 7-9B instruction-tuned models (Table current)")
n_per_lang = len(S[("llama", "base")]["ar"]["std"])
add("NPerLang", f"{n_per_lang}", src(("llama", "base")), "examples per model-condition per language")
add("NPerCell", f"{n_per_lang // 9}", src(("llama", "base")), "examples per grid cell")
add("GemmaNPerLang", f"{len(S[('gemma', 'base')]['ar']['std'])}", src(("gemma", "base")),
    "Gemma examples per condition per language (8k cells excluded)")
add("NeedlePool", f"{len(set(k[2] for l in LANGS for k in S[('llama', 'base')][l]['keys']))}",
    src(("llama", "base")), "distinct XQuAD items used as needles")
add("NeedleParagraphs", f"{len(set(PARA[k[2]] for l in LANGS for k in S[('llama', 'base')][l]['keys']))}",
    src(("llama", "base")), "distinct paragraphs among needle items (bootstrap clusters)")
add("EnSftTrainN", f"{len(load_from_disk(str(ROOT / 'data/train')))}", "data/train", "en-SFT SQuAD training items")
add("NParagraphs", f"{len(set(XQ['en']['context']))}", "data/xquad/en", "unique XQuAD paragraphs")
add("NQuestions", f"{len(XQ['en'])}", "data/xquad/en", "XQuAD question-answer pairs per language")
add("DemoIdx", "1102", "scripts/phaseR_cheap_fixes.sh", "XQuAD index of the one-shot demonstration")

# --------------------------------------------------------------------------- QK-share appendix
qk = json.load(open(M_IN / "qk_bootstrap_ci.json"))
for a in ["en-SFT", "ar-SFT", "zh-SFT", "hi-SFT", "th-SFT", "de-SFT"]:
    base = f"Qk{camel(a.replace('-SFT', ''))}"
    add(f"{base}Mean", f"{qk[a]['mean']:.3f}", "metrics/qk_bootstrap_ci.json", f"{a} mean relative QK share")
    add(f"{base}Lo", f"{qk[a]['ci_lo']:.3f}", "metrics/qk_bootstrap_ci.json", f"{a} QK share CI low")
    add(f"{base}Hi", f"{qk[a]['ci_hi']:.3f}", "metrics/qk_bootstrap_ci.json", f"{a} QK share CI high")
    if "p_vs_en" in qk[a]:
        add(f"{base}P", f"{qk[a]['p_vs_en']:.3f}", "metrics/qk_bootstrap_ci.json",
            f"{a} vs en-SFT permutation p-value (two-sided)")

# --------------------------------------------------------------------------- robustness: translation scoring
# tr  = max(native F1, token F1 of NLLB-translated prediction vs English gold)
# trc = containment accuracy (MLNeedle's metric): gold contained in prediction, either language
for mdl in ["llama", "gemma", "mistral"]:
    if mdl not in ACTIVE:
        continue
    for cond in ["base", "en_sft"]:
        k = (mdl, cond)
        for metric in ["tr", "trc"]:
            g_std = group_mean(k, LATIN, "std") - group_mean(k, NONLATIN, "std")
            g_m = group_mean(k, LATIN, metric) - group_mean(k, NONLATIN, metric)
            base = f"{camel(mdl)}{camel(cond)}"
            add(f"{base}Gap{camel(metric)}", f1(g_m), src(k), f"{mdl} {cond}: Latin minus non-Latin, {metric}")
            add(f"{base}GapClosedPct{camel(metric)}", f"{100 * (1 - g_m / g_std):.0f}", src(k),
                f"{mdl} {cond}: % of standard-F1 gap removed under {metric}")
    for metric in ["tr", "trc", "nat"]:
        gains = [mean((mdl, a), l, metric) - mean((mdl, "en_sft"), l, metric)
                 for a in TRANSFER[mdl] for l in NONLATIN if a != f"{l}_sft"]
        add(f"{camel(mdl)}TransferMean{camel(metric)}Gain", f"{np.mean(gains):+.1f}",
            src(*[(mdl, a) for a in TRANSFER[mdl]]), f"{mdl}: mean off-diagonal gain over en-SFT under {metric}")
        if mdl == "llama":
            # headline aggregate: ar/zh-SFT, the adapter set shared with Gemma/Mistral and the matched control
            gains = [mean((mdl, a), l, metric) - mean((mdl, "en_sft"), l, metric)
                     for a in ["ar_sft", "zh_sft"] for l in NONLATIN if a != f"{l}_sft"]
            add(f"LlamaTransferArZh{camel(metric)}Gain", f"{np.mean(gains):+.1f}",
                src(("llama", "ar_sft"), ("llama", "zh_sft")), f"llama ar/zh-SFT mean off-diagonal gain under {metric}")

# paired bootstrap CI of the off-diagonal transfer gain (examples are identical across conditions)
def transfer_ci(mdl, adapters, metric, ref="en_sft"):
    diffs, cls = [], []
    for a in adapters:
        for l in NONLATIN:
            if a == f"{l}_sft":
                continue
            A, B = S[(mdl, ref)][l], S[(mdl, a)][l]
            assert A["keys"] == B["keys"], f"unpaired {mdl} {a} {l}"
            diffs.append(B[metric] - A[metric])
            cls.append(A["cl"])
    return cluster_boot(diffs, cls)[1:]


for mdl in ["llama", "gemma", "mistral"]:
    if mdl not in ACTIVE:
        continue
    adapters = ["ar_sft", "zh_sft"] if mdl != "llama" else TRANSFER["llama"]
    for metric in ["sa"]:
        lo, hi = transfer_ci(mdl, adapters, metric)
        s_ = src(*[(mdl, a) for a in adapters], (mdl, "en_sft"))
        add(f"{camel(mdl)}Transfer{camel(metric)}Lo", f"{lo:+.1f}", s_, f"{mdl}: transfer {metric} gain 95% CI low (paired)")
        add(f"{camel(mdl)}Transfer{camel(metric)}Hi", f"{hi:+.1f}", s_, f"{mdl}: transfer {metric} gain 95% CI high (paired)")
    if mdl == "llama":
        lo, hi = transfer_ci(mdl, ["ar_sft", "zh_sft"], "sa")
        add("LlamaTransferArZhSaLo", f"{lo:+.1f}", src(("llama", "ar_sft"), ("llama", "zh_sft")), "llama ar/zh SA gain CI low")
        add("LlamaTransferArZhSaHi", f"{hi:+.1f}", src(("llama", "ar_sft"), ("llama", "zh_sft")), "llama ar/zh SA gain CI high")
    if mdl != "llama":
        _, lo, hi = paired_ci((mdl, "en_sft"), (mdl, "en_matched"), NONLATIN, "sa")
        s_ = src((mdl, "en_matched"), (mdl, "en_sft"))
        add(f"{camel(mdl)}EnMatchedGainSaLo", f"{lo:+.1f}", s_, f"{mdl}: matched en-SFT SA gain CI low")
        add(f"{camel(mdl)}EnMatchedGainSaHi", f"{hi:+.1f}", s_, f"{mdl}: matched en-SFT SA gain CI high")

# ar/zh-SFT minus matched en-SFT (same XQuAD content, English) on non-Latin targets: familiarity test
for mdl in ["llama", "gemma", "mistral"]:
    if mdl not in ACTIVE:
        continue
    diffs, cls = [], []
    for a in ["ar_sft", "zh_sft"]:
        for l in NONLATIN:
            if a == f"{l}_sft":
                continue
            A, B = S[(mdl, "en_matched")][l], S[(mdl, a)][l]
            assert A["keys"] == B["keys"]
            diffs.append(B["sa"] - A["sa"]); cls.append(A["cl"])
    m_, lo, hi = cluster_boot(diffs, cls)
    s_ = src((mdl, "ar_sft"), (mdl, "zh_sft"), (mdl, "en_matched"))
    add(f"{camel(mdl)}TransferVsMatchedSa", f"{m_:+.1f}", s_, f"{mdl}: ar/zh-SFT minus matched en-SFT, SA, off-diagonal")
    add(f"{camel(mdl)}TransferVsMatchedSaLo", f"{lo:+.1f}", s_, "CI low (paragraph-clustered)")
    add(f"{camel(mdl)}TransferVsMatchedSaHi", f"{hi:+.1f}", s_, "CI high (paragraph-clustered)")

# matched en-SFT controls (content familiarity) for Gemma/Mistral: gain over en-SFT on non-Latin
for mdl in ["gemma", "mistral"]:
    if mdl not in ACTIVE:
        continue
    for metric in ["std", "sa"]:
        d = group_mean((mdl, "en_matched"), NONLATIN, metric) - group_mean((mdl, "en_sft"), NONLATIN, metric)
        add(f"{camel(mdl)}EnMatchedGain{camel(metric)}", f"{d:+.1f}", src((mdl, "en_matched"), (mdl, "en_sft")),
            f"{mdl}: matched en-SFT minus en-SFT, mean {metric} over non-Latin")

# --------------------------------------------------------------------------- current instruction-tuned models
def gap(k, metric):
    return group_mean(k, LATIN, metric) - group_mean(k, NONLATIN, metric)


def add_decomposition(prefix, k, label):
    """Split the script-aware gap reduction into segmentation (native, official-style) and
    English credit (relative to the segmentation-fixed gap)."""
    gs, gn, ga = gap(k, "std"), gap(k, "nat"), gap(k, "sa")
    add(f"{prefix}GapNat", f1(gn), src(k), f"{label}: gap under official-style native F1")
    add(f"{prefix}GapClosedSegPct", f"{100 * (1 - gn / gs):.0f}", src(k),
        f"{label}: % of standard gap removed by official normalization/segmentation alone")
    add(f"{prefix}GapClosedEngPct", f"{100 * (1 - ga / gn):.0f}", src(k),
        f"{label}: % of the segmentation-fixed gap removed by crediting English answers")
    return 100 * (1 - ga / gn)


for mdl, cond in [("llama", "base"), ("llama", "en_sft"), ("gemma", "base"), ("gemma", "en_sft"),
                  ("mistral", "base"), ("mistral", "en_sft"), ("llama", "base_bf"), ("llama", "en_sft_bf")]:
    if (mdl, cond) in S:
        add_decomposition(f"{camel(mdl)}{camel(cond)}", (mdl, cond), f"{mdl} {cond}")


def contrib_gap(k_with, k_abs):
    c = {l: mean(k_with, l, "sa") - mean(k_abs, l, "sa") for l in LANGS}
    return np.mean([c[l] for l in LATIN]) - np.mean([c[l] for l in NONLATIN])


inst_eng, inst_closed, inst_eng_closed = [], [], []
for key in ["llama"] + list(INSTRUCT):
    k, ka = (key, "inst"), (key, "inst_absent")
    if k not in S:
        continue
    b = f"Inst{camel(key)}"
    gs, ga = gap(k, "std"), gap(k, "sa")
    add(f"{b}GapStd", f1(gs), src(k), f"{INSTRUCT_NAME[key]}: Latin minus non-Latin, standard F1")
    add(f"{b}GapSa", f1(ga), src(k), f"{INSTRUCT_NAME[key]}: Latin minus non-Latin, script-aware F1")
    add(f"{b}GapClosedPct", f"{100 * (1 - ga / gs):.0f}" if gs > 0 else "--", src(k),
        f"{INSTRUCT_NAME[key]}: % of standard gap removed by script-aware scoring")
    add(f"{b}ContribGap", f1(contrib_gap(k, ka)), src(k, ka), f"{INSTRUCT_NAME[key]}: residual needle-contribution gap")
    add(f"{b}NonLatinStd", f1(group_mean(k, NONLATIN, "std")), src(k), f"{INSTRUCT_NAME[key]}: non-Latin standard F1")
    add(f"{b}NonLatinSa", f1(group_mean(k, NONLATIN, "sa")), src(k), f"{INSTRUCT_NAME[key]}: non-Latin script-aware F1")
    e = 100 * group_mean(k, NONLATIN, "eng")
    add(f"{b}NonLatinEng", f"{e:.0f}", src(k), f"{INSTRUCT_NAME[key]}: % English answers on non-Latin haystacks")
    inst_eng.append(e)
    if gs > 0:
        inst_closed.append(100 * (1 - ga / gs))
    inst_eng_closed.append(add_decomposition(b, k, INSTRUCT_NAME[key]))
if inst_eng:
    add("InstEngMin", f"{min(inst_eng):.0f}", "derived", "min % English answers over instruct models")
    add("InstEngMax", f"{max(inst_eng):.0f}", "derived", "max % English answers over instruct models")
    add("InstClosedMin", f"{min(inst_closed):.0f}", "derived", "min % gap removed over instruct models")
    add("InstClosedMax", f"{max(inst_closed):.0f}", "derived", "max % gap removed over instruct models")
    add("InstEngClosedMin", f"{min(inst_eng_closed):.0f}", "derived", "min % of segmentation-fixed gap removed by English credit, instruct")
    add("InstEngClosedMax", f"{max(inst_eng_closed):.0f}", "derived", "max % of segmentation-fixed gap removed by English credit, instruct")

# --------------------------------------------------------------------------- full precision (bf16) check
for cond in ["base", "en_sft"]:
    k, q4 = ("llama", f"{cond}_bf"), ("llama", cond)
    if k not in S:
        continue
    b = f"Llama{camel(cond)}Bf"
    add(f"{b}GapStd", f1(gap(k, "std")), src(k), f"llama {cond} bf16: standard gap")
    add(f"{b}GapSa", f1(gap(k, "sa")), src(k), f"llama {cond} bf16: script-aware gap")
    add(f"{b}GapClosedPct", f"{100 * (1 - gap(k, 'sa') / gap(k, 'std')):.0f}", src(k), f"llama {cond} bf16: % gap removed")
    add(f"{b}EngDiff", f"{100 * (group_mean(k, NONLATIN, 'eng') - group_mean(q4, NONLATIN, 'eng')):+.1f}",
        src(k, q4), f"llama {cond}: bf16 minus 4-bit, % English answers on non-Latin")

# --------------------------------------------------------------------------- question in the haystack language
q_eng_en, q_eng_same, q_engclosed_same, q_nat_shrinks, q_sa_rise_sig = [], [], [], [], []
q_sa_shrinks = []
for (mdl, cond) in QSAME:
    k, kq = (mdl, cond), (mdl, f"{cond}_qsame")
    if kq not in S:
        continue
    for l in LANGS:
        assert S[k][l]["keys"] == S[kq][l]["keys"], f"qsame unpaired {k} {l}"
    b = f"Qsame{camel(mdl)}{camel(cond)}"
    e_en, e_q = 100 * group_mean(k, NONLATIN, "eng"), 100 * group_mean(kq, NONLATIN, "eng")
    add(f"{b}EngEnQ", f"{e_en:.0f}", src(k), f"{mdl} {cond}: % English answers on non-Latin, English question")
    add(f"{b}Eng", f"{e_q:.0f}", src(kq), f"{mdl} {cond}: % English answers on non-Latin, question in haystack language")
    for metric in ["std", "nat", "sa"]:
        add(f"{b}Gap{camel(metric)}EnQ", f1(gap(k, metric)), src(k), f"{mdl} {cond}: Latin minus non-Latin, {metric}, English question")
        add(f"{b}Gap{camel(metric)}", f1(gap(kq, metric)), src(kq), f"{mdl} {cond} qsame: Latin minus non-Latin, {metric}")
        add(f"{b}NonLatin{camel(metric)}", f1(group_mean(kq, NONLATIN, metric)), src(kq),
            f"{mdl} {cond} qsame: non-Latin mean {metric}")
    m_, lo, hi = paired_ci(k, kq, NONLATIN, "sa")
    add(f"{b}SaDiff", f"{m_:+.1f}", src(k, kq), f"{mdl} {cond}: non-Latin SA, haystack-language minus English question")
    add(f"{b}SaDiffLo", f"{lo:+.1f}", src(k, kq), "CI low (paragraph-clustered)")
    add(f"{b}SaDiffHi", f"{hi:+.1f}", src(k, kq), "CI high (paragraph-clustered)")
    gn, ga = gap(kq, "nat"), gap(kq, "sa")
    q_eng_en.append(e_en); q_eng_same.append(e_q)
    q_nat_shrinks.append(gap(kq, "nat") < gap(k, "nat"))
    q_sa_rise_sig.append(lo > 0)
    q_sa_shrinks.append(gap(kq, "sa") < gap(k, "sa"))
    q_engclosed_same.append(100 * (1 - ga / gn) if gn > 0 else np.nan)
if q_eng_same:
    s_ = "derived (phaseX qsame vs English-question runs)"
    add("QsameN", f"{len(q_eng_same)}", s_, "number of question-language comparisons")
    add("QsameEngEnQMin", f"{min(q_eng_en):.0f}", s_, "min % English answers, English question")
    add("QsameEngEnQMax", f"{max(q_eng_en):.0f}", s_, "max % English answers, English question")
    add("QsameEngMin", f"{min(q_eng_same):.0f}", s_, "min % English answers, haystack-language question")
    add("QsameEngMax", f"{max(q_eng_same):.0f}", s_, "max % English answers, haystack-language question")
    # the abstract says the native gap shrinks for "all" systems tested
    assert all(q_nat_shrinks), "main.tex claims the native-F1 gap shrinks for all qsame systems"
    add("QsameNatShrinkN", f"{sum(q_nat_shrinks)}", s_, "comparisons where the native-F1 gap is smaller with a haystack-language question")
    add("QsameSaShrinkN", f"{sum(q_sa_shrinks)}", s_, "comparisons where the SA gap is smaller with a haystack-language question")
    add("QsameSaRiseSigN", f"{sum(q_sa_rise_sig)}", s_, "comparisons where non-Latin SA rises with CI excluding zero")

# --------------------------------------------------------------------------- gap CIs (paragraph bootstrap)
def gap_boot(k, metrics, max_len=None, n=N_BOOT, seed=1):
    """Bootstrap draws of the Latin-minus-non-Latin gap per metric, resampling needle paragraphs
    (one shared resample per draw for all languages and metrics, so ratios of gaps are valid)."""
    rng = np.random.default_rng(seed)
    per = {}
    for l in LANGS:
        sel = np.array([max_len is None or kk[0] <= max_len for kk in S[k][l]["keys"]])
        cl = S[k][l]["cl"][sel]
        per[l] = (cl, {m: S[k][l][m][sel] for m in metrics})
    ids = np.unique(np.concatenate([per[l][0] for l in LANGS]))
    idx = {i: j for j, i in enumerate(ids)}
    sums = {l: {m: np.bincount([idx[c] for c in per[l][0]], weights=per[l][1][m], minlength=len(ids))
                for m in metrics} for l in LANGS}
    cnts = {l: np.bincount([idx[c] for c in per[l][0]], minlength=len(ids)) for l in LANGS}
    out = {m: [] for m in metrics}
    for _ in range(n):
        w = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))
        lm = {l: {m: (sums[l][m] * w).sum() / (cnts[l] * w).sum() for m in metrics} for l in LANGS}
        for m in metrics:
            out[m].append(np.mean([lm[l][m] for l in LATIN]) - np.mean([lm[l][m] for l in NONLATIN]))
    return {m: np.array(v) for m, v in out.items()}


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


# --------------------------------------------------------------------------- larger models
if ("qwenbig", "inst") in S:
    k, ka = ("qwenbig", "inst"), ("qwenbig", "inst_absent")
    b = "Qwenbig"
    add(f"{b}NonLatinEng", f"{100 * group_mean(k, NONLATIN, 'eng'):.0f}", src(k), "Qwen2.5-32B: % English answers on non-Latin")
    for metric in ["std", "sa"]:
        add(f"{b}Gap{camel(metric)}", f1(gap(k, metric)), src(k), f"Qwen2.5-32B: gap under {metric}")
    add_decomposition(b, k, "Qwen2.5-32B-Instruct")
    add(f"{b}ContribGap", f1(contrib_gap(k, ka)), src(k, ka), "Qwen2.5-32B: residual needle-contribution gap")
    gb = gap_boot(k, ["std", "nat", "sa"])
    for m in gb:
        lo, hi = ci(gb[m])
        add(f"{b}Gap{camel(m)}Lo", f1(lo), src(k), f"Qwen2.5-32B: {m} gap 95% CI low (paragraph bootstrap)")
        add(f"{b}Gap{camel(m)}Hi", f1(hi), src(k), f"Qwen2.5-32B: {m} gap 95% CI high (paragraph bootstrap)")


def short_mean(k, langs, metric, max_len=4000):
    """Mean over cells with context length <= max_len (for models without 8k cells)."""
    return float(np.mean([S[k][l][metric][[kk[0] <= max_len for kk in S[k][l]["keys"]]].mean() for l in langs]))


if ("llamabig", "base") in S:
    for k, b in [(("llamabig", "base"), "Llamabig"), (("llama", "base"), "LlamaBaseShort")]:
        add(f"{b}NonLatinEng", f"{100 * short_mean(k, NONLATIN, 'eng'):.0f}", src(k), f"{k}: % English on non-Latin, 2k/4k cells")
        g = {m: short_mean(k, LATIN, m) - short_mean(k, NONLATIN, m) for m in ["std", "nat", "sa"]}
        for m in g:
            add(f"{b}Gap{camel(m)}", f1(g[m]), src(k), f"{k}: gap under {m}, 2k/4k cells")
        add(f"{b}GapClosedEngPct", f"{100 * (1 - g['sa'] / g['nat']):.0f}", src(k),
            f"{k}: % of native gap removed by English credit, 2k/4k cells")
        gb = gap_boot(k, ["nat", "sa"], max_len=4000)
        lo, hi = ci(100 * (1 - gb["sa"] / gb["nat"]))
        add(f"{b}GapClosedEngPctLo", f"{lo:.0f}", src(k), f"{k}: English-credit share, 95% CI low, 2k/4k cells")
        add(f"{b}GapClosedEngPctHi", f"{hi:.0f}", src(k), f"{k}: English-credit share, 95% CI high, 2k/4k cells")

# --------------------------------------------------------------------------- MLQA G-XLT
MLQA_RUNS = {"llamabase": ("mlqa_llama_base.json", "Llama-3.1-8B (base)"),
             "llamaensft": ("mlqa_llama_en_sft.json", "Llama-3.1-8B + en-SFT"),
             "llama": ("mlqa_llama_inst.json", INSTRUCT_NAME["llama"])}
MLQA_RUNS.update({k: (f"mlqa_{v}.json", INSTRUCT_NAME[k]) for k, v in INSTRUCT.items()})
MLQA_NL, MLQA_LA = ["ar", "zh", "hi"], ["de", "es"]


def score_mlqa(fname):
    rows = json.load(open(M_IN / fname))["results"]
    out = {}
    for lang in ["ar", "zh", "hi", "vi", "de", "es"]:
        rs = [r for r in rows if r["lang"] == lang]
        std, sa, eng, nl_ = [], [], [], []
        for r in rs:
            s_ = max(f1_score(r["pred"], g) for g in r["answers"])
            assert abs(s_ - r["F1 Score"]) < 1e-6, f"{fname}: stored F1 mismatch"
            nat = max(nat_f1(r["pred"], g, lang) for g in r["answers"])
            e = max(f1_score(r["pred"], g) for g in r["en_answers"])
            std.append(s_); sa.append(max(nat, e)); eng.append(is_english(r["pred"])); nl_.append(nat)
        out[lang] = {"std": np.mean(std), "sa": np.mean(sa), "eng": 100 * np.mean(eng), "n": len(rs),
                     "nat": np.mean(nl_)}
    return out


mlqa_closed, mlqa_eng_closed, mlqa_groups = [], [], []
for key, (fname, label) in MLQA_RUNS.items():
    if not (M_IN / fname).exists():
        continue
    r = score_mlqa(fname)
    b = f"Mlqa{camel(key)}"
    for lang in r:
        for met in ["std", "sa"]:
            add(f"{b}{camel(lang)}{camel(met)}", f1(r[lang][met]), fname, f"MLQA {label} {met} F1 on {lang}")
        add(f"{b}{camel(lang)}Eng", f"{r[lang]['eng']:.0f}", fname, f"MLQA {label} % English answers on {lang}")
    nl = {m: np.mean([r[l][m] for l in MLQA_NL]) for m in ["std", "sa", "eng", "nat"]}
    la = {m: np.mean([r[l][m] for l in MLQA_LA]) for m in ["std", "sa", "eng", "nat"]}
    gn = la["nat"] - nl["nat"]
    add(f"{b}GapNat", f1(gn), fname, f"MLQA {label}: gap under official-style native F1")
    if gn > 0:
        add(f"{b}GapClosedEngPct", f"{100 * (1 - (la['sa'] - nl['sa']) / gn):.0f}", fname,
            f"MLQA {label}: % of official-style gap removed by crediting English answers")
        mlqa_eng_closed.append(100 * (1 - (la['sa'] - nl['sa']) / gn))
    mlqa_groups.append((nl["eng"], 100 * (1 - (la['sa'] - nl['sa']) / gn) if gn > 0 else None, gn))
    for met in ["std", "sa"]:
        add(f"{b}NonLatin{camel(met)}", f1(nl[met]), fname, f"MLQA {label}: mean {met} over ar/zh/hi")
        add(f"{b}Latin{camel(met)}", f1(la[met]), fname, f"MLQA {label}: mean {met} over de/es")
    add(f"{b}NonLatinEng", f"{nl['eng']:.0f}", fname, f"MLQA {label}: % English answers over ar/zh/hi")
    gs, ga = la["std"] - nl["std"], la["sa"] - nl["sa"]
    add(f"{b}GapStd", f1(gs), fname, f"MLQA {label}: de/es minus ar/zh/hi, standard F1")
    add(f"{b}GapSa", f1(ga), fname, f"MLQA {label}: de/es minus ar/zh/hi, script-aware F1")
    if gs > 0:
        add(f"{b}GapClosedPct", f"{100 * (1 - ga / gs):.0f}", fname, f"MLQA {label}: % gap removed")
        mlqa_closed.append(100 * (1 - ga / gs))
    add(f"{b}N", f"{r['ar']['n']}", fname, "MLQA items per language")
MLQA_ENG_SPLIT = 20   # models answering in English at least this often vs. rarely
hi_ = [g for g in mlqa_groups if g[0] >= MLQA_ENG_SPLIT]
lo_ = [g for g in mlqa_groups if g[0] < MLQA_ENG_SPLIT]
if hi_:
    add("MlqaHiN", f"{len(hi_)}", "derived", "MLQA models answering in English >= split")
    add("MlqaHiEngRateMin", f"{min(g[0] for g in hi_):.0f}", "derived", "min English-answer rate in that group")
    add("MlqaHiEngRateMax", f"{max(g[0] for g in hi_):.0f}", "derived", "max English-answer rate in that group")
    add("MlqaHiEngClosedMin", f"{min(g[1] for g in hi_):.0f}", "derived", "min % of native gap removed by English credit, that group")
if lo_:
    add("MlqaLoEngRateMax", f"{max(g[0] for g in lo_):.0f}", "derived", "max English-answer rate, rarely-English group")
    add("MlqaLoGapNatMax", f1(max(g[2] for g in lo_)), "derived", "max official-style native gap, rarely-English group")
if mlqa_eng_closed:
    add("MlqaEngClosedMin", f"{min(mlqa_eng_closed):.0f}", "derived", "MLQA: min % of official-style gap removed by English credit")
    add("MlqaEngClosedMax", f"{max(mlqa_eng_closed):.0f}", "derived", "MLQA: max % of official-style gap removed by English credit")
if mlqa_closed:
    add("MlqaClosedMin", f"{min(mlqa_closed):.0f}", "derived", "MLQA: min % gap removed across models")
    add("MlqaClosedMax", f"{max(mlqa_closed):.0f}", "derived", "MLQA: max % gap removed across models")

# --------------------------------------------------------------------------- scoring methods vs LLM judge
JUDGE = ROOT / "metrics" / "judge_sample.json"
if JUDGE.exists():
    items = json.load(open(JUDGE))
    judged = np.array([it["judge"] == "YES" for it in items])

    def metric_hits(it):
        lang, pred, gold, en = it["lang"], it["pred"], it["gold"], it["en_gold"]
        std = max(f1_score(pred, g) for g in gold)
        nat = max(nat_f1(pred, g, lang) for g in gold)
        sa = max(nat, max(f1_score(pred, g) for g in en))
        t = to_english(lang, pred)
        tr = max(nat, max(f1_score(t, g) for g in en))
        trc = any(contains(pred, g) for g in gold) or any(contains(t, g) for g in en)
        return {"std": std >= THRESH, "sa": sa >= THRESH, "tr": tr >= THRESH, "trc": trc}

    hits = [metric_hits(it) for it in items]
    nonlatin = np.array([it["lang"] in ("ar", "zh", "hi", "th") for it in items])
    add("JudgeN", f"{len(items)}", "metrics/judge_sample.json", "judged predictions")
    JUDGE_SYSTEM = {"mlqa_gemma2_inst.json": "gemma2_inst", "preds_phaseU_gemma2_inst_standard.json": "gemma2_inst",
                    "mlqa_llama_en_sft.json": "llama_en_sft", "preds_phaseQ_en_sft_standard.json": "llama_en_sft",
                    "mlqa_llama_inst.json": "llama_inst", "preds_phaseU_llama_inst_standard.json": "llama_inst",
                    "mlqa_qwen25_inst.json": "qwen25_inst", "preds_phaseU_qwen3_standard.json": "qwen3",
                    "preds_phaseQ_base_standard.json": "llama_base", "preds_phaseS_llama_ar_sft.json": "llama_ar_sft"}
    _sys = {JUDGE_SYSTEM[it["source"]] for it in items}
    add("JudgeSysN", f"{len(_sys)}", "metrics/judge_sample.json", "systems in the judge sample: " + ", ".join(sorted(_sys)))
    add("JudgeLangN", f"{len({it['lang'] for it in items})}", "metrics/judge_sample.json", "languages in the judge sample")
    _sets = {it["source"] for it in items}
    add("JudgeSetsN", str(len(_sets)), "metrics/judge_sample.json", "prediction sets in the judge sample (system x task)")
    add("JudgeMlqaSetsN", str(sum(x.startswith("mlqa_") for x in _sets)), "metrics/judge_sample.json", "MLQA prediction sets judged")
    add("JudgeNiahSetsN", str(sum(not x.startswith("mlqa_") for x in _sets)), "metrics/judge_sample.json", "NIAH prediction sets judged")
    add("JudgeYesPct", f"{100 * judged.mean():.0f}", "metrics/judge_sample.json", "% judged correct")
    for met in ["std", "sa", "tr", "trc"]:
        h = np.array([x[met] for x in hits])
        for grp, sel in [("All", np.ones(len(items), bool)), ("NonLatin", nonlatin), ("Latin", ~nonlatin)]:
            add(f"JudgeAcc{camel(met)}{grp}", f"{100 * (h[sel] == judged[sel]).mean():.0f}", "metrics/judge_sample.json",
                f"% agreement of {met} (F1>=50 / contains) with the judge, {grp}")
        miss = (~h) & judged
        add(f"JudgeMiss{camel(met)}NonLatin", f"{100 * miss[nonlatin].sum() / judged[nonlatin].sum():.0f}",
            "metrics/judge_sample.json", f"% of judge-correct non-Latin answers that {met} marks wrong")
        add(f"JudgeMiss{camel(met)}Latin", f"{100 * miss[~nonlatin].sum() / judged[~nonlatin].sum():.0f}",
            "metrics/judge_sample.json", f"% of judge-correct Latin answers that {met} marks wrong")
        if met in ("std", "sa"):
            eng_out = np.array([is_english(it["pred"]) for it in items])
            for oname, osel in [("Eng", eng_out), ("Native", ~eng_out)]:
                sel = nonlatin & osel
                add(f"JudgeMiss{camel(met)}{oname}Out", f"{100 * (miss & sel).sum() / (judged & sel).sum():.0f}",
                    "metrics/judge_sample.json", f"non-Latin {oname} answers: % of judge-correct that {met} marks wrong")
                add(f"JudgeFalse{camel(met)}{oname}Out", f"{100 * (h & ~judged & sel).sum() / (~judged & sel).sum():.0f}",
                    "metrics/judge_sample.json", f"non-Latin {oname} answers: % of judge-incorrect that {met} marks right")
        fa = h & ~judged
        add(f"JudgeFalse{camel(met)}Latin", f"{100 * fa[~nonlatin].sum() / (~judged[~nonlatin]).sum():.0f}",
            "metrics/judge_sample.json", f"% of judge-incorrect Latin answers that {met} marks right")
        add(f"JudgeFalse{camel(met)}NonLatin", f"{100 * fa[nonlatin].sum() / (~judged[nonlatin]).sum():.0f}",
            "metrics/judge_sample.json", f"% of judge-incorrect non-Latin answers that {met} marks right")
        add(f"JudgeFalse{camel(met)}All", f"{100 * fa.sum() / (~judged).sum():.0f}",
            "metrics/judge_sample.json", f"% of judge-incorrect answers that {met} marks right")
    HUMAN = ROOT / "notes" / "human_check.csv"
    import csv as _csv
    rows = list(_csv.DictReader(open(HUMAN, encoding="utf-8"))) if HUMAN.exists() else []
    filled = [r for r in rows if r["your_judgment (YES/NO)"].strip().upper() in ("YES", "NO")]
    if len(filled) == len(rows) and rows:
        keys = json.load(open(ROOT / "metrics" / "human_check_keys.json"))
        by_key = {(it["source"], it["lang"], str(it["key"])): it for it in items}
        agree = [by_key[(k["source"], k["lang"], str(k["key"]))]["judge"] == r["your_judgment (YES/NO)"].strip().upper()
                 for k, r in zip(keys, rows)]
        add("HumanJudgeAgreePct", f"{100 * np.mean(agree):.0f}", "notes/human_check.csv", "% human-judge agreement")
        add("HumanN", f"{len(rows)}", "notes/human_check.csv", "human-checked items")

# --------------------------------------------------------------------------- example table
FONT = {"ar": r"\arabicfont", "zh": r"\zhfont", "hi": r"\hindifont", "th": r"\thaifont"}


def tex_escape(s):
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")]:
        s = s.replace(a, b)
    return s


k = ("llama", "en_sft")
ex_rows = []
used_en = set()
for l in NONLATIN:
    d = S[k][l]
    for i, r in enumerate(d["rows"]):
        gold_en = XQ["en"][r["idx"]]["answers"]["text"][0]
        if (d["std"][i] == 0 and d["eng"][i] and d["eng_f1"][i] == 100 and len(r["pred"]) <= 30
                and gold_en not in used_en):
            used_en.add(gold_en)
            name = {"ar": "Arabic", "zh": "Chinese", "hi": "Hindi", "th": "Thai"}[l]
            ex_rows.append(f"{name} & {{{FONT[l]} {tex_escape(r['answer'])}}} & "
                           f"{tex_escape(gold_en)} & {tex_escape(r['pred'])} & {d['std'][i]:.0f} \\\\  "
                           f"% idx={r['idx']} L={r['Context Length']} D={r['Depth (%)']}")
            break
    else:
        raise RuntimeError(f"no qualifying example for {l}")
(OUT / "v2_examples.tex").write_text(
    "% AUTO-GENERATED by analysis/generate_macros_v2.py from " + S[k]["_file"] + "\n"
    "\\begin{tabular}{lllll}\n\\toprule\n"
    "\\textbf{Lang.} & \\textbf{Gold span} & \\textbf{English gold} & \\textbf{Prediction} & \\textbf{F1} \\\\\n"
    "\\midrule\n" + "\n".join(ex_rows) + "\n\\bottomrule\n\\end{tabular}\n")

# --------------------------------------------------------------------------- Table 2 display: share removed
# A share of a tiny gap is noise, so the table shows a dash where the native gap is below REM_MIN_GAP F1.
REM_MIN_GAP = 2.0
add("RemMinGap", f"{REM_MIN_GAP:.0f}", "analysis/generate_macros_v2.py", "min native gap (F1) for showing share removed")
for pre in ["LlamaBase", "LlamaEnSft"] + [f"Inst{camel(k)}" for k in ["llama"] + list(INSTRUCT)] + \
        [f"Mlqa{camel(k)}" for k in MLQA_RUNS]:
    if f"{pre}GapNat" in macros and f"{pre}GapClosedEngPct" in macros:
        gn = float(macros[f"{pre}GapNat"]["value"].replace(r"\ensuremath{-}", "-"))
        add(f"{pre}RemShow", macros[f"{pre}GapClosedEngPct"]["value"] if gn >= REM_MIN_GAP else "--",
            macros[f"{pre}GapClosedEngPct"]["source"], f"{pre}: share removed for Table 2 (dash if native gap < {REM_MIN_GAP})")


# --------------------------------------------------------------------------- what predicts the artifact's size
# Across the NIAH systems of Table 2: share of the native gap removed by English credit vs. (a) the rate
# of English answers and (b) the rate of correct English answers (English, F1 >= 50 vs. English gold).
ART_SYS = {"LlamaBase": ("llama", "base"), "LlamaEnSft": ("llama", "en_sft"),
           **{f"Inst{camel(k)}": (k, "inst") for k in ["llama"] + list(INSTRUCT)}}
eng_rate, corr_rate, removed = [], [], []
for pre, k in ART_SYS.items():
    if k not in S:
        continue
    corr = float(np.mean([np.mean((S[k][l]["eng"] == 1) & (S[k][l]["eng_f1"] >= THRESH)) for l in NONLATIN]))
    add(f"{pre}NonLatinCorrEng", f"{100 * corr:.0f}", src(k), f"{pre}: % non-Latin answers that are correct English")
    eng_rate.append(group_mean(k, NONLATIN, "eng"))
    corr_rate.append(corr)
    removed.append(100 * (1 - gap(k, "sa") / gap(k, "nat")))
if len(removed) >= 6:
    add("ArtifactN", f"{len(removed)}", "derived", "NIAH systems in the artifact-size correlation")
    add("ArtifactRhoEng", f"{stats.spearmanr(eng_rate, removed)[0]:.2f}", "derived",
        "Spearman rho: English-answer rate vs share of native gap removed")
    add("ArtifactRhoCorrEng", f"{stats.spearmanr(corr_rate, removed)[0]:.2f}", "derived",
        "Spearman rho: correct-English-answer rate vs share of native gap removed")


# --------------------------------------------------------------------------- headline CIs and significance
# Placed last with its own RNG so adding it does not shift any earlier bootstrap draw.
SIG_RNG = np.random.default_rng(2026)


def lang_mean_draws(per_lang, n=N_BOOT):
    """per_lang: {lang: (clusters, {name: values})}. Returns {lang: {name: draws}} of per-language
    means under one shared resample of needle paragraphs per draw."""
    ids = np.unique(np.concatenate([c for c, _ in per_lang.values()]))
    pos = {i: j for j, i in enumerate(ids)}
    W = SIG_RNG.integers(0, len(ids), (n, len(ids)))
    W = np.stack([np.bincount(w, minlength=len(ids)) for w in W])          # n x clusters
    out = {}
    for l, (cl, vals) in per_lang.items():
        j = np.array([pos[c] for c in cl])
        cnt = W @ np.bincount(j, minlength=len(ids))
        out[l] = {m: (W @ np.bincount(j, weights=v, minlength=len(ids))) / cnt for m, v in vals.items()}
    return out


def gap_draws(draws, m):
    return np.mean([draws[l][m] for l in LATIN], 0) - np.mean([draws[l][m] for l in NONLATIN], 0)


def add_ci(name, draws, fmt, source, desc):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    add(f"{name}Lo", fmt(lo), source, f"{desc}: 95% CI low (paragraph bootstrap)")
    add(f"{name}Hi", fmt(hi), source, f"{desc}: 95% CI high (paragraph bootstrap)")


pct = lambda x: f"{x:.0f}"
sgn = lambda x: f"{x:+.1f}"

# English-credit share of the native gap
for mdl, cond in [("llama", "base"), ("llama", "en_sft"), ("gemma", "en_sft"), ("mistral", "en_sft")]:
    k = (mdl, cond)
    d = lang_mean_draws({l: (S[k][l]["cl"], {"nat": S[k][l]["nat"], "sa": S[k][l]["sa"]}) for l in LANGS})
    add_ci(f"{camel(mdl)}{camel(cond)}GapClosedEngPct", 100 * (1 - gap_draws(d, "sa") / gap_draws(d, "nat")),
           pct, src(k), f"{mdl} {cond}: % of native gap removed by English credit")

# residual script penalty in needle contribution (paired with/without needle per example)
for mdl, cond, absent in [("llama", "base", "base_absent"), ("llama", "en_sft", "en_sft_absent"),
                          ("llama", "inst", "inst_absent"), ("gemma", "en_sft", "en_sft_absent"),
                          ("mistral", "en_sft", "en_sft_absent")]:
    kw, ka = (mdl, cond), (mdl, absent)
    for l in LANGS:
        assert S[kw][l]["keys"] == S[ka][l]["keys"], f"unpaired contribution {kw} {l}"
    d = lang_mean_draws({l: (S[kw][l]["cl"], {"c": S[kw][l]["sa"] - S[ka][l]["sa"]}) for l in LANGS})
    add_ci(f"{camel(mdl)}{camel(cond)}ContribGap", gap_draws(d, "c"), f1, src(kw, ka),
           f"{mdl} {cond}: needle-contribution gap")

# shares of zero-F1 non-Latin answers (Llama en-SFT): ratio of sums over resampled paragraphs
k = ("llama", "en_sft")
per = {}
for l in NONLATIN:
    f_ = S[k][l]["std"] == 0
    e_ = S[k][l]["eng"] == 1
    c_ = S[k][l]["eng_f1"] >= THRESH
    per[l] = (S[k][l]["cl"], {"fail": f_.astype(float), "eng": (f_ & e_).astype(float),
                              "corr": (f_ & e_ & c_).astype(float)})
cl_all = np.concatenate([per[l][0] for l in NONLATIN])
v_all = {m: np.concatenate([per[l][1][m] for l in NONLATIN]) for m in ["fail", "eng", "corr"]}
d = lang_mean_draws({"all": (cl_all, v_all)})["all"]          # means of indicators; ratios = shares
add_ci("FailEnglishPct", 100 * d["eng"] / d["fail"], pct, src(k), "share of zero-F1 non-Latin answers that are English")
add_ci("FailCorrectEnglishPct", 100 * d["corr"] / d["fail"], pct, src(k),
       "share of zero-F1 non-Latin answers that are correct English")

# question-language shrink of the gap (paired per example: English question minus same-language)
shrink_sig = []
for (mdl, cond) in QSAME:
    k, kq = (mdl, cond), (mdl, f"{cond}_qsame")
    d = lang_mean_draws({l: (S[k][l]["cl"], {m: S[k][l][m] - S[kq][l][m] for m in ["nat", "sa"]}) for l in LANGS})
    b = f"Qsame{camel(mdl)}{camel(cond)}"
    for m in ["nat", "sa"]:
        point = gap(k, m) - gap(kq, m)
        add(f"{b}{camel(m)}Shrink", f1(point), src(k, kq), f"{mdl} {cond}: {m} gap, English minus haystack-language question")
        g = gap_draws(d, m)
        add_ci(f"{b}{camel(m)}Shrink", g, f1, src(k, kq), f"{mdl} {cond}: {m} gap shrink")
        if m == "nat":
            shrink_sig.append(np.percentile(g, 2.5) > 0)
add("QsameNatShrinkSigN", f"{sum(shrink_sig)}", "derived", "qsame systems whose native-gap shrink CI excludes zero")


# paired approximate randomization with paragraph-level swaps (the needle pool has few paragraphs,
# so per-example swaps would treat correlated examples as independent)
AR_SHUFFLES = 100000


def ar_test(diffs, clusters, n=AR_SHUFFLES):
    d, c = np.concatenate(diffs), np.concatenate(clusters)
    ids = np.unique(c)
    sums = np.array([d[c == i].sum() for i in ids])
    obs = abs(sums.sum())
    signs = SIG_RNG.choice([-1.0, 1.0], size=(n, len(ids)))
    return float((1 + (np.abs(signs @ sums) >= obs - 1e-9).sum()) / (n + 1))


def paired_diffs(cells):
    """cells: list of (key_a, key_b, lang, metric) -> per-example b - a diffs and clusters."""
    diffs, cls = [], []
    for ka, kb, l, m in cells:
        A, B = S[ka][l], S[kb][l]
        assert A["keys"] == B["keys"], f"unpaired {ka} {kb} {l}"
        diffs.append(B[m] - A[m]); cls.append(A["cl"])
    return diffs, cls


NAME = {"llama": "Llama", "gemma": "Gemma", "mistral": "Mistral"}
SYS = {("llama", "base"): "Llama base", ("llama", "en_sft"): "Llama en-SFT", ("llama", "inst"): "Llama-Inst.",
       ("qwen", "inst"): "Qwen2.5-7B-Inst.", ("gemmatwo", "inst"): "Gemma-2-9B-it",
       ("mistralinst", "inst"): "Mistral-7B-Inst."}
tests = []   # (group, label, macro prefix, cells)
for mdl in ["llama", "gemma", "mistral"]:
    for cond in ["base", "en_sft"]:
        tests.append(("Demonstration (Std)", f"{NAME[mdl]} {'base' if cond == 'base' else 'en-SFT'}",
                      f"{NAME[mdl]}{camel(cond)}DemoVs{camel(cond)}Std",
                      [((mdl, cond), (mdl, f"{cond}_demo"), l, "std") for l in NONLATIN]))
for cond in ["base", "en_sft"]:
    tests.append(("Instruction (Std)", f"Llama {'base' if cond == 'base' else 'en-SFT'}",
                  f"Llama{camel(cond)}InstrVs{camel(cond)}Std",
                  [(("llama", cond), ("llama", f"{cond}_instr"), l, "std") for l in NONLATIN]))
for ref, grp, tag in [("en_sft", "ar/zh-SFT vs.\\ en-SFT (EL)", "TransferArZhSa"),
                      ("en_matched", "ar/zh-SFT vs.\\ matched (EL)", "TransferVsMatchedSa")]:
    for mdl in ["llama", "gemma", "mistral"]:
        cells = [((mdl, ref), (mdl, a), l, "sa") for a in ["ar_sft", "zh_sft"] for l in NONLATIN if a != f"{l}_sft"]
        tests.append((grp, NAME[mdl], f"{NAME[mdl]}{tag}", cells))
for (mdl, cond) in QSAME:
    tests.append(("Same-language question (EL)", SYS[(mdl, cond)], f"Qsame{camel(mdl)}{camel(cond)}Sa",
                  [((mdl, cond), (mdl, f"{cond}_qsame"), l, "sa") for l in NONLATIN]))

# CI macros computed earlier for the same comparisons (Lo/Hi suffixes)
CI_MACRO = {"LlamaTransferArZhSa": "LlamaTransferArZhSa", "GemmaTransferArZhSa": "GemmaTransferSa",
            "MistralTransferArZhSa": "MistralTransferSa"}
CI_MACRO.update({f"Qsame{camel(m)}{camel(c)}Sa": f"Qsame{camel(m)}{camel(c)}SaDiff" for (m, c) in QSAME})
rows = []
for grp, label, prefix, cells in tests:
    diffs, cls = paired_diffs(cells)
    m_ = float(np.concatenate(diffs).mean())
    ci_name = CI_MACRO.get(prefix, prefix)
    lo, hi = macros[f"{ci_name}Lo"]["value"], macros[f"{ci_name}Hi"]["value"]
    p = ar_test(diffs, cls)
    rows.append([grp, label, prefix, m_, lo, hi, p])
# Holm adjustment over the whole family
# Holm within each family of related comparisons (one family per table block)
adj = [0.0] * len(rows)
for fam in dict.fromkeys(r[0] for r in rows):
    ids = [i for i, r in enumerate(rows) if r[0] == fam]
    running = 0.0
    for rank, i in enumerate(sorted(ids, key=lambda j: rows[j][6])):
        running = max(running, min(1.0, (len(ids) - rank) * rows[i][6]))
        adj[i] = running


def fmt_p(p):
    return r"$<$0.001" if p < 0.001 else f"{p:.3f}"


for r, pa in zip(rows, adj):
    add(f"{r[2]}ArP", fmt_p(r[6]), "derived (paired approximate randomization)", f"{r[1]} {r[0]}: AR p")
    add(f"{r[2]}ArPHolm", fmt_p(pa), "derived (Holm over the significance table)", f"{r[1]} {r[0]}: Holm-adjusted AR p")
add("QsameSaSigHolmN", f"{sum(pa < 0.05 for r, pa in zip(rows, adj) if r[2].startswith('Qsame'))}",
    "derived", "same-language-question SA rises significant after Holm")
add("SigShuffles", f"{AR_SHUFFLES:,}".replace(",", "{,}"), "analysis/generate_macros_v2.py", "AR shuffles")
for r, pa in zip(rows, adj):   # table markers: significant after Holm
    add(f"{r[2]}Mark", r"\rlap{$^{*}$}" if pa < 0.05 else "", "derived (Holm)", f"{r[1]} {r[0]}: Holm-significance marker")
add("SigFamiliesN", f"{len(dict.fromkeys(r[0] for r in rows))}", "derived", "families for Holm correction")
vm = [float(macros[f"{m}TransferVsMatchedSa"]["value"].replace(r"\ensuremath{-}", "-")) for m in ["Llama", "Gemma", "Mistral"]]
add("TransferVsMatchedMin", f"{min(vm):.0f}", "derived", "smallest ar/zh-vs-matched SA residual over families")
add("TransferVsMatchedMax", f"{max(vm):.0f}", "derived", "largest ar/zh-vs-matched SA residual over families")
assert all(v > 0 for v in vm), "paper says the matched residual is consistent in sign (positive) across families"
add("TransferVsMatchedAllPos", "yes" if all(v > 0 for v in vm) else "no", "derived", "all three residuals positive")
add("SigTestsN", f"{len(rows)}", "derived", "number of paired comparisons in the significance table")
add("SigHolmSigN", f"{sum(pa < 0.05 for pa in adj)}", "derived", "comparisons significant at 0.05 after Holm")
lines = [r"\begin{tabular}{ll r r r r}", r"\toprule",
         r"\textbf{Comparison} & & \textbf{$\Delta$} & \textbf{95\% CI} & \textbf{$p$} & \textbf{$p_{\text{Holm}}$} \\",
         r"\midrule"]
prev = None
for r, pa in zip(rows, adj):
    if prev is not None and r[0] != prev:
        lines.append(r"\midrule")
    g = r[0] if r[0] != prev else ""
    t = lambda x: f"{x:+.1f}".replace("-", r"\ensuremath{-}")
    lines.append(f"{g} & {r[1]} & {t(r[3])} & [{r[4]}, {r[5]}] & {fmt_p(r[6])} & {fmt_p(pa)} \\\\")
    prev = r[0]
lines += [r"\bottomrule", r"\end{tabular}"]
if not PARTIAL:
    (OUT / "v2_significance.tex").write_text("\n".join(lines) + "\n")

# --------------------------------------------------------------------------- counterfactual needle (phaseY)
# Numeric answers swapped in the needle; paragraphs with the original number removed from distractors.
# Outcome per counterfactual prediction: "new" (all new numbers, no original), "orig" (any original
# number), "other". Digits are normalized from Arabic-Indic, Persian, Devanagari and Thai forms.
EASTERN_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹०१२३४५६७८९๐๑๒๓๔๕๖๗๘๙", "0123456789" * 4)


def cf_outcome(pred, orig, new):
    runs = set(re.findall(r"\d+", pred.translate(EASTERN_DIGITS)))
    if any(o in runs for o in orig):
        return "orig"
    if all(n in runs for n in new):
        return "new"
    return "other"


for model_key, fname in [("Base", "preds_phaseY_cf_base.json"), ("EnSft", "preds_phaseY_cf_en_sft.json")]:
    if not (M_IN / fname).exists():
        continue
    rows = json.load(open(M_IN / fname))["results"]
    # exclude items whose swap changed a digit run's length (thousands-separated numbers such as
    # "70,000", whose "000" run was replaced by a single digit in the run; see scripts/evaluate_counterfactual.py)
    n_all = len({r["idx"] for r in rows})
    rows = [r for r in rows if all(len(o) == len(n) for o, n in zip(r["orig"], r["new"]))]
    if "CfExcludedN" not in macros:
        add("CfExcludedN", f"{n_all - len({r['idx'] for r in rows})}", fname, "counterfactual items dropped (swap changed a run's length)")
    new_in_orig = np.mean([cf_outcome(r["pred"], r["new"], r["new"]) == "orig" for r in rows if r["cond"] == "original"])
    add(f"Cf{model_key}NewInOrigPct", f"{100 * new_in_orig:.1f}", fname, "original-needle answers that contain the new number")
    if "CfItemsN" not in macros:
        add("CfItemsN", f"{len({r['idx'] for r in rows})}", fname, "counterfactual items")
    for grp, langs in [("NonLatin", NONLATIN), ("Latin", LATIN)]:
        cf = [r for r in rows if r["cond"] == "counterfactual" and r["lang"] in langs]
        og = [r for r in rows if r["cond"] == "original" and r["lang"] in langs]
        outs = Counter(cf_outcome(r["pred"], r["orig"], r["new"]) for r in cf)
        for o, name in [("new", "New"), ("orig", "Orig"), ("other", "Other")]:
            add(f"Cf{model_key}{grp}{name}Pct", f"{100 * outs[o] / len(cf):.0f}", fname,
                f"Llama {model_key} counterfactual needle, {grp}: % answers giving the {o} number")
        # what the "other" answers are: a different number, part of a multi-number new answer, or no number
        sub = Counter()
        for r in cf:
            if cf_outcome(r["pred"], r["orig"], r["new"]) != "other":
                continue
            runs = set(re.findall(r"\d+", r["pred"].translate(EASTERN_DIGITS)))
            sub["NoNum" if not runs else "Partial" if any(n in runs for n in r["new"]) else "DiffNum"] += 1
        for name in ["DiffNum", "Partial", "NoNum"]:
            add(f"Cf{model_key}{grp}Other{name}Pct", f"{100 * sub[name] / len(cf):.0f}", fname,
                f"Llama {model_key} counterfactual, {grp}: % answers that are 'other' of type {name}")
        base_ok = np.mean([cf_outcome(r["pred"], r["orig"], r["orig"]) == "orig" for r in og])
        add(f"Cf{model_key}{grp}OrigCondPct", f"{100 * base_ok:.0f}", fname,
            f"Llama {model_key} original needle, {grp}: % answers giving the (correct) original number")
        ind = np.array([cf_outcome(r["pred"], r["orig"], r["new"]) == "new" for r in cf], float)
        cl = np.array([PARA[r["idx"]] for r in cf])
        _, lo, hi = cluster_boot([ind * 100], [cl])
        add(f"Cf{model_key}{grp}NewPctLo", f"{lo:.0f}", fname, "CI low (paragraph bootstrap)")
        add(f"Cf{model_key}{grp}NewPctHi", f"{hi:.0f}", fname, "CI high (paragraph bootstrap)")

# --------------------------------------------------------------------------- held-out-content transfer (phaseZ)
# ar/zh-SFT trained on XQuAD without the 35 needle paragraphs, vs. the held-out matched English adapter
# and a SQuAD adapter of the same size (990 items). Off-diagonal non-Latin cells, paired by example.
NEEDLE_POOL_N = 200   # scripts/evaluate.py / scripts/train.py needle pool: the first 200 XQuAD items
HO = [("ar_sft_ho", "ar"), ("zh_sft_ho", "zh")]
if all(("llama", a) in S for a, _ in HO) and ("llama", "en_matched_ho") in S:
    s_ho = src(*[("llama", a) for a, _ in HO], ("llama", "en_matched_ho"), ("llama", "en_sft_small"))
    for ref, rname in [("en_matched_ho", "Matched"), ("en_sft_small", "Squad")]:
        for metric in ["std", "sa"]:
            diffs, cls = [], []
            for a, own in HO:
                for l in NONLATIN:
                    if l == own:
                        continue
                    A, B = S[("llama", ref)][l], S[("llama", a)][l]
                    assert A["keys"] == B["keys"], f"unpaired held-out {a} {l}"
                    diffs.append(B[metric] - A[metric]); cls.append(A["cl"])
            m_, lo, hi = cluster_boot(diffs, cls)
            b = f"HoTransferVs{rname}{camel(metric)}"
            add(b, f"{m_:+.1f}", s_ho, f"held-out ar/zh-SFT minus {ref}, {metric}, off-diagonal non-Latin")
            add(f"{b}Lo", f"{lo:+.1f}", s_ho, "CI low (paragraph bootstrap)")
            add(f"{b}Hi", f"{hi:+.1f}", s_ho, "CI high (paragraph bootstrap)")
            add(f"{b}ArP", fmt_p(ar_test(diffs, cls)), s_ho, "paired approximate randomization p (paragraph swaps)")
    needle_ctx = set(XQ["en"]["context"][:NEEDLE_POOL_N])
    add("HoTrainN", f"{sum(c not in needle_ctx for c in XQ['en']['context'])}", "data/xquad",
        "XQuAD items left after removing the needle paragraphs (held-out adapter training size)")
    for k, name in [("ar_sft_ho", "Ar"), ("zh_sft_ho", "Zh"), ("en_matched_ho", "Matched"), ("en_sft_small", "Squad")]:
        add(f"Ho{name}NonLatinEng", f"{100 * group_mean(('llama', k), NONLATIN, 'eng'):.0f}", src(("llama", k)),
            f"held-out {k}: % English answers on non-Latin haystacks")

# --------------------------------------------------------------------------- topic-cue control (phaseZ)
# Needle replaced by another paragraph of the same article without the answer. Compared, per example,
# with the needle-absent and standard runs of the same model. Item 123 has no valid cue and is dropped.
NO_CUE_IDX = {123}
for cond, name in [("base", "Base"), ("en_sft", "EnSft")]:
    kc, ka, ks = ("llama", f"{cond}_cue"), ("llama", f"{cond}_absent"), ("llama", cond)
    if kc not in S:
        continue
    for grp, langs in [("NonLatin", NONLATIN), ("Latin", LATIN)]:
        vals = {"cue": [], "absent": [], "std": []}
        diffs, cls = [], []
        for l in langs:
            assert S[kc][l]["keys"] == S[ka][l]["keys"] == S[ks][l]["keys"], f"unpaired cue {cond} {l}"
            keep = np.array([kk[2] not in NO_CUE_IDX for kk in S[kc][l]["keys"]])
            vals["cue"].append(S[kc][l]["sa"][keep].mean())
            vals["absent"].append(S[ka][l]["sa"][keep].mean())
            vals["std"].append(S[ks][l]["sa"][keep].mean())
            diffs.append(S[kc][l]["sa"][keep] - S[ka][l]["sa"][keep]); cls.append(S[kc][l]["cl"][keep])
        for v, vname in [("cue", "Cue"), ("absent", "Absent"), ("std", "Needle")]:
            add(f"Cue{name}{grp}{vname}Sa", f1(np.mean(vals[v])), src(kc, ka, ks),
                f"Llama {cond}, {grp}: SA F1 with {v} haystack (item 123 excluded)")
        m_, lo, hi = cluster_boot(diffs, cls)
        add(f"Cue{name}{grp}MinusAbsent", f"{m_:+.1f}", src(kc, ka), f"Llama {cond}, {grp}: SA cue minus absent")
        add(f"Cue{name}{grp}MinusAbsentLo", f"{lo:+.1f}", src(kc, ka), "CI low (paragraph bootstrap)")
        add(f"Cue{name}{grp}MinusAbsentHi", f"{hi:+.1f}", src(kc, ka), "CI high (paragraph bootstrap)")

# --------------------------------------------------------------------------- at-scale harness study
# metrics/scale_summary.json is written by analysis/scale_analysis.py from the per-sample harness logs.
SCALE = M_IN / "scale_summary.json"
if SCALE.exists():
    sc = json.load(open(SCALE))
    srcs = "metrics/scale_summary.json"
    runs_ = sc["runs"]
    add("ScaleRuns", f"{sum('mlqa_sa_nonlatin' in r for r in runs_.values())}", srcs, "harness runs (model x prompting)")
    add("ScaleModels", f"{len({r['model'] for r in runs_.values()})}", srcs, "distinct models in the harness study")
    add("ScaleFamilies", f"{len({r['family'] for r in runs_.values()})}", srcs, "model families (by publisher) in the harness study")
    add("ScalePerModelN", f"{len(sc['per_model_runs'])}", srcs, "one run per model (instruct: chat template; base: none)")
    for key, tag in [("mlqa_sa_nonlatin", "Fwd"), ("mlqa_sa_rev_nonlatin", "Rev"), ("xor_nonlatin", "Xor")]:
        rk = sc["rank_per_model"][key]
        add(f"Model{tag}MeanGain", f"{rk['mean_gain']:+.1f}", srcs, f"{key}, one run per model: mean gain")
        add(f"Model{tag}GainTenN", f"{rk['runs_gain_10plus']}", srcs, f"{key}, per model: models gaining >= 10 F1")
        add(f"Model{tag}Tau", f"{rk['kendall_tau']:.2f}", srcs, f"{key}, per model: Kendall tau stock vs fair")
        add(f"Model{tag}MoveFiveN", f"{rk['runs_moving_5plus']}", srcs, f"{key}, per model: models moving >= 5 ranks")
        add(f"Model{tag}TopFiveKept", f"{rk['top5_overlap']}", srcs, f"{key}, per model: stock top 5 kept")
        add(f"Model{tag}MaxGain", f"{rk['max_gain']:+.1f}", srcs, f"{key}, per model: largest gain")
        add(f"Scale{tag}MoveFiveShare", f"{sc['rank'][key]['share_moving_5plus']:.0f}", srcs, f"{key}, all runs: % moving >= 5 ranks")
    dfn = sc["definitions"]
    for k, nm in [("gain_thresh", "ScaleGainThresh"), ("move_thresh", "ScaleMoveThresh"), ("top_k", "ScaleTopK"),
                  ("long_chars", "ScaleLongChars"), ("max_gen_toks", "ScaleMaxGenToks")]:
        add(nm, f"{dfn[k]}", "analysis/scale_analysis.py", f"definition: {k}")
    fmt_b = lambda v: f"{v:g}"
    add("ScaleSizeMin", fmt_b(dfn["size_min_b"]), srcs, "smallest model (B parameters)")
    add("ScaleSizeMax", fmt_b(dfn["size_max_b"]), srcs, "largest model (B parameters)")
    nt = sc["rank_per_model_notpl"]["mlqa_sa_nonlatin"]
    add("ModelNoTplFwdTau", f"{nt['kendall_tau']:.2f}", srcs, "per model, instruct WITHOUT chat template: tau")
    add("ModelNoTplFwdMeanGain", f"{nt['mean_gain']:+.1f}", srcs, "per model, no template: mean gain")
    add("ModelNoTplFwdMoveFiveN", f"{nt['runs_moving_5plus']}", srcs, "per model, no template: models moving >= 5 ranks")
    add("ScaleEmptyMaxPerModel", f"{sc['per_model_empty_max']:.0f}", srcs, "largest empty share among per-model runs (%)")
    add("ScaleLongMaxPerModel", f"{sc['per_model_long_max']:.0f}", srcs, "largest long-answer share among per-model runs (%)")
    tr = sc["truncated"]
    add("ScaleTruncMax", f"{max(tr.values())}", srcs, "most prompts truncated in any run (harness left-truncation)")
    add("ScaleTruncRunsN", f"{sum(v > 0 for v in tr.values())}", srcs, "runs with any truncated prompt")
    add("ScaleEmptyMax", f"{max(sc['empty_share'].values()):.0f}", srcs, "largest share of empty answers in a run (%)")
    add("ScaleLongMax", f"{max(sc['long_share'].values()):.0f}", srcs, "largest share of answers >= 600 characters in a run (%)")
    for key, tag in [("mlqa_sa_nonlatin", "Fwd"), ("mlqa_sa_rev_nonlatin", "Rev"), ("xor_nonlatin", "Xor"),
                     ("mlqa_sa_latin", "FwdLatin"), ("xor_latin", "XorLatin")]:
        rk = sc["rank"][key]
        add(f"Scale{tag}MeanGain", f"{rk['mean_gain']:+.1f}", srcs, f"{key}: mean F1 gain from crediting the other language")
        add(f"Scale{tag}MaxGain", f"{rk['max_gain']:+.1f}", srcs, f"{key}: largest gain")
        add(f"Scale{tag}GainTenN", f"{rk['runs_gain_10plus']}", srcs, f"{key}: runs gaining >= 10 F1")
        add(f"Scale{tag}Tau", f"{rk['kendall_tau']:.2f}", srcs, f"{key}: Kendall tau, stock vs fair ranking")
        add(f"Scale{tag}MoveFiveN", f"{rk['runs_moving_5plus']}", srcs, f"{key}: runs moving >= 5 ranks")
        add(f"Scale{tag}TopFiveKept", f"{rk['top5_overlap']}", srcs, f"{key}: stock top-5 runs still in the fair top 5")
        add(f"Scale{tag}MaxRise", f"{rk['max_rank_rise']:.0f}", srcs, f"{key}: largest rise in rank")
    fwd_eng = [r["mlqa_sa_nonlatin"]["english_output"] for r in runs_.values()]
    add("ScaleFwdEngMin", f"{min(fwd_eng):.0f}", srcs, "forward non-Latin: lowest English-answer rate")
    add("ScaleFwdEngMax", f"{max(fwd_eng):.0f}", srcs, "forward non-Latin: highest English-answer rate")
    gbc = sc["gain_by_answer_class_nonlatin"]
    add("ScaleFwdGainShareEnglish", f"{gbc['mlqa_sa']['english']['share_of_gain']:.0f}", srcs, "forward: % of gain from English answers")
    add("ScaleFwdGainShareNumbers", f"{gbc['mlqa_sa']['noletters']['share_of_gain']:.1f}", srcs, "forward: % of gain from letter-free answers (one run per model)")
    add("ScaleRevGainShareNative", f"{gbc['mlqa_sa_rev']['other']['share_of_gain']:.1f}", srcs, "reverse: % of gain from question-language answers")
    add("ScaleMlqaItemsAr", f"{runs_[next(iter(runs_))]['mlqa_sa_per_lang']['ar']['n']}", srcs, "MLQA ar items per run")
    add("ScaleXorItems", f"{sum(v['n'] for v in runs_[next(iter(runs_))]['xor_per_lang'].values())}", srcs, "XOR-TyDi items per run")
    # equivalence of the companion tasks with the stock harness tasks (vLLM backend), from the logged samples
    def _samples(task):
        fs = sorted((ROOT / "results_scale" / f"vcheck_{task}").glob(f"*/samples_{task}_*.jsonl"))
        return {json.loads(l)["doc_id"]: json.loads(l) for l in open(fs[-1])} if fs else {}
    a_, b_ = _samples("mlqa_ar_en"), _samples("mlqa_sa_ar_en")
    if a_ and b_:
        add("ScaleEquivN", f"{len(a_)}", "results_scale/vcheck_*", "items in the stock-vs-companion check")
        add("ScaleEquivSame", f"{sum(a_[k]['filtered_resps'][0] == b_[k]['filtered_resps'][0] and abs(a_[k]['f1'] - b_[k]['f1']) < 1e-12 for k in a_)}",
            "results_scale/vcheck_*", "items with identical generation and native F1")

# --------------------------------------------------------------------------- duplicate needles in standard haystacks
# The standard distractor pool contains the needle paragraph, so some haystacks hold a second full
# copy (analysis/needle_duplicates.py replays the Llama sampling). Report how the main gaps move
# when those haystacks are dropped.
DUP = json.load(open(M_IN / "needle_duplicates_llama.json"))
add("DupNeedlePct", f"{100 * np.mean([v > 0 for v in DUP.values()]):.0f}", "needle_duplicates_llama.json",
    "% of Llama standard haystacks whose distractors contain a full copy of the needle")
_cell = {}
for kk, v in DUP.items():
    l, L, _, _ = kk.split("|")
    _cell.setdefault((l, L), []).append(v > 0)
add("DupNeedleMaxPct", f"{100 * max(np.mean(x) for x in _cell.values()):.0f}", "needle_duplicates_llama.json",
    "largest % of duplicate-needle haystacks in any language x length")


def gap_nodup(k, metric):
    def m(l):
        keep = np.array([DUP[f"{l}|{L}|{D}|{i}"] == 0 for (L, D, i) in S[k][l]["keys"]])
        return S[k][l][metric][keep].mean()
    return np.mean([m(l) for l in LATIN]) - np.mean([m(l) for l in NONLATIN])


for cond in ["base", "en_sft"]:
    k, b = ("llama", cond), f"Llama{camel(cond)}NoDup"
    gn, ga = gap_nodup(k, "nat"), gap_nodup(k, "sa")
    add(f"{b}GapNat", f1(gn), src(k) + " ; needle_duplicates_llama.json",
        f"llama {cond}: native gap without duplicate-needle haystacks")
    add(f"{b}GapSa", f1(ga), src(k) + " ; needle_duplicates_llama.json",
        f"llama {cond}: SA gap without duplicate-needle haystacks")
    add(f"{b}GapClosedEngPct", f"{100 * (1 - ga / gn):.0f}", src(k) + " ; needle_duplicates_llama.json",
        f"llama {cond}: % of native gap removed by English credit, without duplicate-needle haystacks")

# --------------------------------------------------------------------------- published xMRC conclusion (Gao et al. 2025)
XMRC = ROOT / "metrics" / "xmrc_summary.json"
if XMRC.exists():
    xs = json.load(open(XMRC))
    XNAME = {"llama-3.1-base-8b": "BaseEight", "llama-3.1-base-70b": "BaseSeventy",
             "llama-3.1-instruct-8b": "InstEight", "llama-3.1-instruct-70b": "InstSeventy"}
    for m, r in xs["models"].items():
        if m not in XNAME:   # Llama-3.1 rows; the other families get their own macros below
            continue
        b = "Xmrc" + XNAME[m]
        add(f"{b}F", f"{r['enx_f1']:.1f}", "metrics/xmrc_summary.json", f"{m}: en-x mean F1, our reproduction")
        add(f"{b}Pub", f"{r['enx_published']:.1f}", "Gao et al. 2025 Table 7 (mean of 11 languages)",
            f"{m}: published en-x mean F1")
        add(f"{b}Sa", f"{r['enx_sa']:.1f}", "metrics/xmrc_summary.json", f"{m}: en-x mean script-aware F1")
        add(f"{b}Eng", f"{r['nonlatin_english_output']:.0f}", "metrics/xmrc_summary.json",
            f"{m}: % English answers, non-Latin question languages")
        add(f"{b}Native", f"{r['nonlatin_native_output']:.1f}", "metrics/xmrc_summary.json",
            f"{m}: % answers in the question's script (letters, not English), non-Latin question languages")
    for m in ["llama-3.1-instruct-70b"]:
        r = xs["models"][m]
        add(f"Xmrc{XNAME[m]}EnEnF", f"{r['en_en_f1']:.1f}", "metrics/xmrc_summary.json", f"{m}: en-en F1, our reproduction")
        add(f"Xmrc{XNAME[m]}EnEnPub", f"{r['en_en_published']:.1f}", "Gao et al. 2025 Table 1", f"{m}: published en-en F1")
    add("XmrcNX", f"{xs['n_question_langs']}", "metrics/xmrc_summary.json", "number of non-English question languages")
    add("XmrcMaxDiff", f"{max(xs['models'][m]['max_abs_diff_published'] for m in XNAME):.1f}",
        "metrics/xmrc_summary.json", "largest |ours - published| per-language en-x F1 over the four Llama-3.1 models")
    add("XmrcN", f"{xs['n_items_per_lang']}", "metrics/xmrc_summary.json", "test items per question language")
    CN = {"post_8b": "PostEight", "post_70b": "PostSeventy", "scale_base": "ScaleBase", "scale_inst": "ScaleInst",
          "scale_minus_post_70b": "ScaleMinusPost", "post_70b_pm": "MpPostSeventy", "scale_base_pm": "MpScaleBase",
          "scale_minus_post_70b_pm": "MpScaleMinusPost", "post_qwen72_pm": "MpPostQwenSeventyTwo",
          "post_70b_rev": "RevPost", "scale_base_rev": "RevScale", "scale_minus_post_70b_rev": "RevScaleMinusPost"}
    for c, r in xs["contrasts"].items():
        for met, lab in [("f1", "F"), ("sa", "Sa"), ("ce", "Ce"), ("cx", "Cx")]:
            if met not in r:
                continue
            v = r[met]
            add(f"Xmrc{CN[c]}{lab}", f"{v['diff']:+.1f}", "metrics/xmrc_summary.json", f"{c}: difference in en-x {met}")
            add(f"Xmrc{CN[c]}{lab}Lo", f"{v['lo']:+.1f}", "metrics/xmrc_summary.json", f"{c} {met}: 95% paragraph-bootstrap CI low")
            add(f"Xmrc{CN[c]}{lab}Hi", f"{v['hi']:+.1f}", "metrics/xmrc_summary.json", f"{c} {met}: 95% paragraph-bootstrap CI high")
    # all reproduced models and every base/post-trained pair
    S_ = "metrics/xmrc_summary.json"
    add("XmrcAllN", f"{xs['n_models']}", S_, "models reproduced from Gao et al.")
    add("XmrcAllMaxMeanDiff", f"{xs['max_abs_diff_mean_published']:.1f}", S_, "largest |ours - published| mean en-x F1, all models")
    add("XmrcAllMaxLangDiff", f"{xs['max_abs_diff_lang_published']:.1f}", S_,
        "largest |ours - published| per-language en-x F1, models with per-language published scores")
    ps_ = xs["post_summary"]
    add("XmrcPairsN", f"{ps_['n_pairs']}", S_, "base/post-trained pairs")
    add("XmrcPairsShrinkN", f"{ps_['n_shrink']}", S_, "pairs whose post-training gain is smaller under SA F1")
    add("XmrcPairsMeanF", f"{ps_['mean_f1']:+.1f}", S_, "mean post-training gain over pairs, their F1")
    add("XmrcPairsMeanSa", f"{ps_['mean_sa']:+.1f}", S_, "mean post-training gain over pairs, SA F1")
    if "mean_cx" in xs["post_summary"]:
        ps2 = xs["post_summary"]
        add("XmrcPairsMeanCx", f"{ps2['mean_cx']:+.1f}", "metrics/xmrc_summary.json", "mean post-training gain over pairs, containment of either reference")
        add("XmrcPairsMeanCxExclTypo", f"{ps2['mean_cx_excl_qwen72']:+.1f}", "metrics/xmrc_summary.json", "same, without the Qwen-2.5-72B pair")
        add("XmrcPairsCxPosN", str(ps2["n_cx_positive"]), "metrics/xmrc_summary.json", "pairs whose containment post-training gain CI is above zero")
    if "mean_f1_excl_qwen72" in xs["post_summary"]:
        add("XmrcPairsMeanFExclTypo", f"{xs['post_summary']['mean_f1_excl_qwen72']:+.1f}", "metrics/xmrc_summary.json", "mean post-training gain (F1), without the Qwen-2.5-72B pair")
        add("XmrcPairsMeanSaExclTypo", f"{xs['post_summary']['mean_sa_excl_qwen72']:+.1f}", "metrics/xmrc_summary.json", "mean post-training gain (SA), without the Qwen-2.5-72B pair")
    add("XmrcShrinkRho", f"{ps_['rho_shrink_base_qlang']:.2f}", S_,
        "Spearman: shrink of post-training gain vs base model's question-language answer rate")
    add("XmrcShrinkP", f"{ps_['p_shrink_base_qlang']:.3f}", S_, "p of that Spearman correlation")
    pmv = xs["per_model_variant"]
    _eq = xs["contrasts"]["scale_minus_post_70b_pm"]["f1"]
    add("XmrcMpScaleMinusPostFEqMargin", f"{_eq['eq_margin']:.1f}", S_,
        "prompt-matched Llama scale minus post, span F1: smallest TOST equivalence margin (90% bootstrap interval, alpha 0.05)")
    add("XmrcPmShrinkN", f"{pmv['n_shrink']}", S_, "one template per model: pairs whose post-training gain shrinks")
    add("XmrcPmShrinkRho", f"{pmv['rho']:.2f}", S_, "one template per model: Spearman shrink vs base question-language rate")
    add("XmrcPmPostSeventyShrinkPct", f"{pmv['post_70b_shrink_pct']:.0f}", S_, "one template per model: Llama 70B shrink %")
    add("XmrcPmScaleMinusPostSa", f"{pmv['scale_minus_post_70b_sa']:+.1f}", S_,
        "one template per model: Llama base scale gain minus 70B post-training gain, SA (means)")
    # their error analysis vs our outputs for Llama-3.1-8B base: F1 matches template v1, language errors v2
    b8 = xs["models"]["llama-3.1-base-8b"]
    add("XmrcBaseEightPubLangErr", f"{b8['published_lang_error_mean']:.2f}", "Gao et al. 2025 Table 1",
        "published mean language-error rate (%), Llama-3.1-8B base")
    for v, nm in [("v1", "Vone"), ("v2", "Vtwo")]:
        add(f"XmrcBaseEight{nm}F", f"{b8['by_template'][v]['enx_f1']:.1f}", S_, f"Llama-3.1-8B base, template {v}: en-x F1")
        add(f"XmrcBaseEight{nm}Native", f"{b8['by_template'][v]['nonlatin_native_output']:.1f}", S_,
            f"Llama-3.1-8B base, template {v}: % question-language answers, non-Latin")
    q15 = xs["models"]["qwen-2.5-base-1.5b"]
    add("XmrcQwenSmallBaseNative", f"{q15['nonlatin_native_output']:.0f}", S_, "Qwen-2.5-1.5B base: % question-language answers")
    for met, lab in [("f1", "F"), ("sa", "Sa")]:
        add(f"XmrcPostQwenSmall{lab}", f"{xs['post']['qwen_1.5b'][met]['diff']:+.1f}", S_, f"Qwen-2.5-1.5B post-training gain, {met}")
    PN = {"gemma_9b": "Gemma", "deepseek_16b": "Deepseek", "mistral_7b": "Mistral", "qwen_7b": "QwenSeven",
          "qwen_72b": "QwenSeventyTwo"}
    for k, nm in PN.items():
        for met, lab in [("f1", "F"), ("sa", "Sa")]:
            add(f"XmrcPost{nm}{lab}", f"{xs['post'][k][met]['diff']:+.1f}", S_, f"{k}: post-training gain, {met}")
    for kind, nm in [("base", "Base"), ("instruct", "Inst")]:
        for met, lab in [("f1", "F"), ("sa", "Sa")]:
            v = xs["qwen_scale"][kind][met]
            add(f"XmrcQwenScale{nm}{lab}", f"{v['diff']:+.1f}", S_, f"Qwen-2.5 {kind} 1.5B->72B, {met}")
    pf, ps = xs["contrasts"]["post_70b"]["f1"]["diff"], xs["contrasts"]["post_70b"]["sa"]["diff"]
    add("XmrcPostSeventyShrinkPct", f"{100 * (1 - ps / pf):.0f}", "metrics/xmrc_summary.json",
        "% of the 70B post-training F1 gain that disappears under script-aware F1")
    pf, ps = xs["contrasts"]["post_8b"]["f1"]["diff"], xs["contrasts"]["post_8b"]["sa"]["diff"]
    add("XmrcPostEightShrinkPct", f"{100 * (1 - ps / pf):.0f}", "metrics/xmrc_summary.json",
        "% of the 8B post-training F1 gain that disappears under script-aware F1")

# --------------------------------------------------------------------------- published EC vs EQ conclusion (Gorodissky et al. 2025)
SEM = ROOT / "metrics" / "sem2025_summary.json"
if SEM.exists():
    ss = json.load(open(SEM))
    S_SRC = "metrics/sem2025_summary.json (analysis/sem2025_gaps.py)"
    SNAME = {"bloomz": "Bloomz", "aya23_8b": "AyaTwentyThree", "aya101": "AyaHundredOne",
             "gemma2_9b_base": "Gemma", "mistral_nemo": "Nemo", "gemma2_9b_it": "GemmaIt"}
    SMET = {"f1": "F", "f1_seg": "FSeg", "sa": "Sa", "sa_seg": "SaSeg"}
    # the text quotes ranges over Aya-23, Aya-101 and Gemma-2-it by naming their ends; keep that true
    _r = {**ss["models"], **ss["robustness"]}
    _trio = ["aya23_8b", "aya101", "gemma2_9b_it"]
    _lo = lambda k: min(_r[m][k]["pct_gap_closed"] for m in _trio)
    _hi = lambda k: max(_r[m][k]["pct_gap_closed"] for m in _trio)
    assert round(_r["aya101"]["sa"]["pct_gap_closed"]) == round(_lo("sa")) and round(_r["aya23_8b"]["sa"]["pct_gap_closed"]) == round(_hi("sa"))
    assert round(_r["aya23_8b"]["f1_seg"]["pct_gap_closed"]) == round(_lo("f1_seg")) and round(_r["gemma2_9b_it"]["f1_seg"]["pct_gap_closed"]) == round(_hi("f1_seg"))
    assert min(_r[m]["sa_seg"]["gap"] for m in _trio) == _r["aya23_8b"]["sa_seg"]["gap"]
    assert max(_r[m]["sa_seg"]["gap"] for m in _trio) == _r["aya101"]["sa_seg"]["gap"]
    for grp in ["models", "robustness"]:
        for m, r in ss[grp].items():
            b = f"Sem{SNAME[m]}"
            add(f"{b}Eq", f1(r["f1"]["eq"]), S_SRC, f"{r['label']}: English-Questions mean HasAns F1 (their metric), ours")
            add(f"{b}Ec", f1(r["f1"]["ec"]), S_SRC, f"{r['label']}: English-Contexts mean HasAns F1 (their metric), ours")
            for k, nm in SMET.items():
                add(f"{b}Gap{nm}", f"{r[k]['gap']:+.1f}", S_SRC, f"{r['label']}: EC minus EQ, {k}")
                add(f"{b}Gap{nm}Lo", f"{r[k]['gap_ci'][0]:+.1f}", S_SRC, f"{r['label']}: EC minus EQ, {k}, 95% CI low")
                add(f"{b}Gap{nm}Hi", f"{r[k]['gap_ci'][1]:+.1f}", S_SRC, f"{r['label']}: EC minus EQ, {k}, 95% CI high")
            add(f"{b}ClosedPct", f"{r['sa_seg']['pct_gap_closed']:.0f}", S_SRC,
                f"{r['label']}: % of the EC-EQ gap removed by SA F1 with segmentation")
            if abs(r["f1"]["gap"]) >= 5:   # shares of a near-zero gap are meaningless (Mistral-Nemo)
                add(f"{b}ClosedPctSegOnly", f"{r['f1_seg']['pct_gap_closed']:.0f}", S_SRC,
                    f"{r['label']}: % of the gap removed by character segmentation alone (no other-language credit)")
                add(f"{b}ClosedPctLangOnly", f"{r['sa']['pct_gap_closed']:.0f}", S_SRC,
                    f"{r['label']}: % of the gap removed by other-language credit alone (no segmentation)")
            if "sa_wseg" in r:   # robustness: word segmentation (jieba, newmm) instead of characters
                add(f"{b}GapSaWseg", f"{r['sa_wseg']['gap']:+.1f}", S_SRC, f"{r['label']}: EC minus EQ, SA F1 with word segmentation")
                add(f"{b}GapSaWsegLo", f"{r['sa_wseg']['gap_ci'][0]:+.1f}", S_SRC, f"{r['label']}: same, 95% CI low")
                add(f"{b}GapSaWsegHi", f"{r['sa_wseg']['gap_ci'][1]:+.1f}", S_SRC, f"{r['label']}: same, 95% CI high")
                add(f"{b}ClosedPctWseg", f"{r['sa_wseg']['pct_gap_closed']:.0f}", S_SRC,
                    f"{r['label']}: % of the EC-EQ gap removed by SA F1 with word segmentation")
            add(f"{b}Eng", f"{r['english_output_eq_nonlatin']:.0f}", S_SRC,
                f"{r['label']}: % English answers, English questions on non-Latin passages")
            if "published" in r:
                add(f"{b}PubEq", f"{r['published']['eq']:.1f}", "Gorodissky et al. 2025, Table 4 (cited)",
                    f"{r['label']}: published English-Questions HasAns F1, Regular prompt")
                add(f"{b}PubEc", f"{r['published']['ec']:.1f}", "Gorodissky et al. 2025, Table 5 (cited)",
                    f"{r['label']}: published English-Contexts HasAns F1, Regular prompt")
                add(f"{b}PubGap", f"{r['published']['gap']:+.1f}", "Gorodissky et al. 2025, Tables 4-5 (cited)",
                    f"{r['label']}: published EC minus EQ")
    add("SemModelsN", str(len(ss["models"])), S_SRC, "open models rerun from Gorodissky et al.")
    add("SemLangN", str(ss["n_langs"]), S_SRC, "languages (incl. English) per side")
    add("SemItemsN", f"{ss['n_answerable_per_direction']:,}", S_SRC, "answerable items per direction")
    add("SemMaxGapDiff", f"{ss['max_abs_gap_diff_vs_published']:.1f}", S_SRC,
        "largest |ours - published| EC-EQ gap over the main models")
    add("SemMaxLevelDiff", f"{ss['max_abs_level_diff_vs_published']:.1f}", S_SRC,
        "largest |ours - published| EQ or EC HasAns F1 over the main models")
    _hw = [(r[k]["gap_ci"][1] - r[k]["gap_ci"][0]) / 2 for r in ss["models"].values() for k in SMET]
    add("SemMaxHalfWidth", f"{max(_hw):.1f}", S_SRC, "largest 95% CI half-width of any main-model EC-EQ gap")
    _cl = [ss["models"][m]["sa_seg"]["pct_gap_closed"] for m in ["bloomz", "aya23_8b"]]
    add("SemClosedMin", f"{min(_cl):.0f}", S_SRC, "BLOOMZ and Aya-23: smaller % of gap removed (SA+seg)")
    add("SemClosedMax", f"{max(_cl):.0f}", S_SRC, "BLOOMZ and Aya-23: larger % of gap removed (SA+seg)")

HPS = ROOT / "metrics" / "harness_prompt_sensitivity.json"
if HPS.exists():
    hp = json.load(open(HPS))
    H_SRC = "metrics/harness_prompt_sensitivity.json (analysis/harness_prompt_sensitivity.py)"
    vv = hp["variants"]
    assert set(vv) == {"p2", "p3", "t07"}, f"prompt-sensitivity variants incomplete: {sorted(vv)}"
    assert abs(hp["stock"]["tau_f1_sa"] - json.load(open(ROOT / "metrics" / "harness_robustness.json"))["tau"]) < 1e-12
    add("HpsVariantsN", str(len(vv)), H_SRC, "prompt/decoding variants of the harness MLQA run")
    add("HpsModelsN", str(hp["n_models"]), H_SRC, "models per variant")
    g = [v["mean_gain"] for v in vv.values()]
    add("HpsGainMin", f"{min(g):.1f}", H_SRC, "smallest mean either-language gain over the variants (F1)")
    add("HpsGainMax", f"{max(g):.1f}", H_SRC, "largest mean either-language gain over the variants (F1)")
    t = [v["tau_f1_sa"] for v in vv.values()]
    add("HpsTauMin", f"{min(t):.2f}", H_SRC, "smallest tau(span F1, SA F1) over the variants")
    add("HpsTauMax", f"{max(t):.2f}", H_SRC, "largest tau(span F1, SA F1) over the variants")
    mv = [v["moved_f1_sa"] for v in vv.values()]
    add("HpsMovedMin", str(min(mv)), H_SRC, "fewest models moving >= threshold places, span vs SA, over the variants")
    add("HpsMovedMax", str(max(mv)), H_SRC, "most models moving >= threshold places, span vs SA, over the variants")
    pt = [vv[k]["tau_f1_vs_stock"] for k in ("p2", "p3")]
    add("HpsPromptTauMin", f"{min(pt):.2f}", H_SRC, "smallest tau between the stock-prompt and other-prompt span-F1 rankings")
    add("HpsPromptTauMax", f"{max(pt):.2f}", H_SRC, "largest tau between the stock-prompt and other-prompt span-F1 rankings")
    add("HpsPromptMovedMax", str(max(vv[k]["moved_f1_vs_stock"] for k in ("p2", "p3"))), H_SRC,
        "most models whose span-F1 rank moves >= threshold places when only the prompt changes")
    add("HpsSampleTau", f"{vv['t07']['tau_f1_vs_stock']:.2f}", H_SRC, "tau between greedy and temperature-0.7 span-F1 rankings")
    add("HpsSampleMoved", str(vv["t07"]["moved_f1_vs_stock"]), H_SRC, "models moving >= threshold places, greedy vs sampled span F1")
    _tcfg = ROOT / "harness_tasks" / "mlqa_sa" / "mlqa_sa_robust_t07_ar_en.yaml"
    _temp = re.search(r"^\s*temperature:\s*([0-9.]+)\s*$", _tcfg.read_text(), re.M).group(1)
    add("HpsTemp", _temp, str(_tcfg.relative_to(ROOT)), "sampling temperature of the decoding variant")

HES = ROOT / "metrics" / "human_sheets_summary.json"
if HES.exists():
    he = json.load(open(HES))
    hw, hy = he["harness_without_author"], he["harness_without_author"]["hypotheses"]
    E_SRC = "metrics/human_sheets_summary.json (human_eval/analyze_sheets.py, frozen)"
    _pre = (ROOT / "human_eval" / "PREREGISTRATION.md").read_text(encoding="utf-8")
    _b = {h: re.search(rf"^- {h}\. .*?at least (\d+)", _pre, re.M | re.S).group(1) for h in ("H1", "H2", "H3")}
    add("HeBoundOne", _b["H1"], "human_eval/PREREGISTRATION.md", "H1 pre-registered bound (points)")
    add("HeBoundTwo", _b["H2"], "human_eval/PREREGISTRATION.md", "H2 pre-registered bound (% judged correct)")
    add("HeBoundThree", _b["H3"], "human_eval/PREREGISTRATION.md", "H3 pre-registered bound (points)")
    add("HeAnnotatorsN", str(len(he["annotators_harness"])), E_SRC, "English annotator files analysed")
    add("HeAnswersN", str(hw["n_answers"]), E_SRC, "labelled answers analysed (after reference-problem exclusions)")
    add("HeRefProbN", str(hw["n_reference_problem"]), E_SRC, "answers excluded for a flagged reference problem")
    for name, k in [("HeOneCont", "H1_containment"), ("HeOneSpan", "H1_span"), ("HeOneDiff", "H1_diff"),
                    ("HeTwoSa", "H2_sa"), ("HeTwoSpan", "H2_span"), ("HeTwoDiff", "H2_diff")]:
        add(name, f"{hy[k]['estimate']:.1f}", E_SRC, f"{k} estimate (population-weighted %, or points)")
        add(name + "Lo", f"{hy[k]['ci'][0]:.1f}", E_SRC, f"{k} 95% interval, low")
        add(name + "Hi", f"{hy[k]['ci'][1]:.1f}", E_SRC, f"{k} 95% interval, high")
    _h3 = hy["H3_form_gap"]
    add("HeThreeShort", f"{_h3['just_the_answer']:.1f}", E_SRC, "% of human-correct short answers span F1 accepts")
    add("HeThreeLong", f"{_h3['longer']:.1f}", E_SRC, "% of human-correct longer answers span F1 accepts")
    add("HeThreeGap", f"{_h3['gap']:.1f}", E_SRC, "H3 gap (points)")
    add("HeThreeGapLo", f"{_h3['gap_ci'][0]:.1f}", E_SRC, "H3 gap 95% interval, low")
    add("HeThreeGapHi", f"{_h3['gap_ci'][1]:.1f}", E_SRC, "H3 gap 95% interval, high")
    add("HeAlpha", f"{hw['krippendorff_alpha_ordinal']:.2f}", E_SRC, "Krippendorff's ordinal alpha, doubly labelled answers")
    add("HeFleiss", f"{he['fleiss_kappa_shared']:.2f}", E_SRC, "Fleiss' kappa (correct / not) on the shared answers")
    for rule, nm in [("span F1", "Span"), ("SA F1", "Sa"), ("containment", "Cont"), ("LLM judge", "Judge")]:
        add(f"HeAgree{nm}", f"{hw['by_rule'][rule]['agreement_reweighted']:.1f}", E_SRC,
            f"{rule}: population-weighted agreement with humans, all labelled answers (%)")
    _grp = {"span-_sa+_cont+": "SaCx", "span-_sa+_cont-": "SaOnly", "span-_sa-_cont+": "CxOnly",
            "span+_sa+_cont-": "NoCx", "agree_correct": "AllYes", "agree_wrong": "AllNo"}
    assert set(_grp) == set(hw["labelled_by_group"])
    for g, nm in _grp.items():
        add(f"HeGrp{nm}N", str(hw["labelled_by_group"][g]), E_SRC, f"labelled answers in group {g}")
        for rule, rn in [("span F1", "Span"), ("SA F1", "Sa"), ("containment", "Cont"), ("LLM judge", "Judge")]:
            add(f"HeGrp{nm}{rn}", f"{hw['by_rule'][rule]['agreement_by_group'][g]:.0f}", E_SRC,
                f"{rule}: agreement with humans in group {g} (%, per model-answer)")
    LOO = ROOT / "metrics" / "human_eval_loo.json"
    lo = json.load(open(LOO))
    L_SRC = "metrics/human_eval_loo.json (analysis/human_eval_loo.py)"
    for k, nm in [("H1_diff", "One"), ("H2_diff", "Two"), ("H3_gap", "Three")]:
        add(f"HeLoo{nm}Min", f"{lo['range'][k]['min_estimate']:.1f}", L_SRC, f"{k}: smallest estimate leaving one annotator out")
        add(f"HeLoo{nm}Max", f"{lo['range'][k]['max_estimate']:.1f}", L_SRC, f"{k}: largest estimate leaving one annotator out")
        add(f"HeLoo{nm}CiLow", f"{lo['range'][k]['min_ci_low']:.1f}", L_SRC, f"{k}: lowest 95% bound leaving one annotator out")
    assert abs(lo["full"]["H1_diff"]["estimate"] - hy["H1_diff"]["estimate"]) < 1e-9
    # sensitivity checks (not preregistered; analysis/human_eval_sensitivity.py) and the corrected content-credit rule
    se = json.load(open(ROOT / "metrics" / "human_eval_sensitivity.json"))
    S_SRC = "metrics/human_eval_sensitivity.json (analysis/human_eval_sensitivity.py; not preregistered)"
    assert abs(se["primary_for_reference"]["H1_diff"]["estimate"] - hy["H1_diff"]["estimate"]) < 1e-9
    for blk, bn in [("question_cluster", "Qc"), ("min_two_labels", "TwoLab"), ("strict_4_only", "Strict"),
                    ("fixed_rule", "Fix")]:
        b = se[blk]["primary"] if blk == "fixed_rule" else se[blk]
        for k, nm in [("H1_diff", "One"), ("H2_diff", "Two"), ("H2_sa", "TwoSa")]:
            add(f"HeSe{bn}{nm}", f"{b[k]['estimate']:.1f}", S_SRC, f"{blk}: {k}")
            add(f"HeSe{bn}{nm}Lo", f"{b[k]['ci'][0]:.1f}", S_SRC, f"{blk}: {k} 95% low")
            add(f"HeSe{bn}{nm}Hi", f"{b[k]['ci'][1]:.1f}", S_SRC, f"{blk}: {k} 95% high")
    add("HeSeQuestionsN", str(se["question_cluster"]["n_questions"]), S_SRC, "distinct questions among labelled answers")
    add("HeSeTwoLabN", str(se["min_two_labels"]["n_answers"]), S_SRC, "answers with two or more labels")
    add("HeSeOneLabPct", f"{se['label_counts']['pct_one_label']:.0f}", S_SRC, "% of analysed answers with one label")
    h3 = se["h3_weighted"]
    for k, nm in [("just_the_answer", "Just"), ("longer", "Long"), ("gap", "Gap")]:
        add(f"HeSeThreeW{nm}", f"{h3[k]:.1f}", S_SRC, f"H3 population-weighted: {k}")
    add("HeSeThreeWGapLo", f"{h3['gap_ci'][0]:.1f}", S_SRC, "H3 weighted gap 95% low")
    add("HeSeThreeWGapHi", f"{h3['gap_ci'][1]:.1f}", S_SRC, "H3 weighted gap 95% high")
    for k, nm in [("just_the_answer", "Just"), ("longer", "Long")]:
        add(f"HeSeCcPrec{nm}", f"{se['cc_precision_form'][k]['precision']:.0f}", S_SRC,
            f"content credit precision (% human-correct among accepted, weighted), {k}")
    rc = se["rejected_correct"]
    add("HeSeRejN", str(rc["n_labelled"]), S_SRC, "labelled answers every score rejects")
    add("HeSeRejCorrN", str(rc["n_human_correct"]), S_SRC, "of those, judged correct")
    add("HeSeRejCorrPct", f"{rc['pct_human_correct']:.0f}", S_SRC, "% of answers every score rejects judged correct")
    add("HeSeRejCorrLongN", str(rc["correct_by_form"]["longer"]), S_SRC, "of those judged correct, longer answers")
    add("HeSeRejCorrEnN", str(rc["correct_by_script"]["english"]), S_SRC, "of those judged correct, English answers")
    for blk, pre in [(se["precision_recall"], "HePr"), (se["fixed_rule"]["precision_recall"], "HePrFix")]:
        for rule, rn in [("span F1", "Span"), ("SA F1", "Sa"), ("containment", "Cont"), ("LLM judge", "Judge")]:
            v = blk[rule]
            add(f"{pre}{rn}Prec", f"{v['precision']:.0f}", S_SRC, f"{rule}: precision vs humans (%, population-weighted)")
            add(f"{pre}{rn}Rec", f"{v['recall']:.0f}", S_SRC, f"{rule}: recall vs humans (%, population-weighted)")
            if pre == "HePr":
                for k, kn in [("precision_ci", "Prec"), ("recall_ci", "Rec")]:
                    add(f"{pre}{rn}{kn}Lo", f"{v[k][0]:.0f}", S_SRC, f"{rule}: {k} low")
                    add(f"{pre}{rn}{kn}Hi", f"{v[k][1]:.0f}", S_SRC, f"{rule}: {k} high")
    add("HePrMinPrec", f"{min(v['precision'] for v in se['precision_recall'].values()):.0f}", S_SRC,
        "lowest precision of any score vs humans (%)")
    cf = json.load(open(ROOT / "metrics" / "human_eval_cc_fix.json"))
    add("HeFixChangedN", str(cf["n_key_answers_whose_verdict_changes"]), "metrics/human_eval_cc_fix.json",
        "sampled answers whose content-credit verdict changes under the corrected rule")
    add("HeFixKeyN", str(cf["n_key_answers"]), "metrics/human_eval_cc_fix.json", "sampled answers")
    # 2x2: language credit x length credit (analysis/two_by_two.py)
    tb = json.load(open(ROOT / "metrics" / "two_by_two.json"))
    T_SRC = "metrics/two_by_two.json (analysis/two_by_two.py)"
    add("TbModelsN", str(tb["n_models"]), T_SRC, "models in the 2x2")
    for k, nm in [("f1", "F"), ("sa", "Sa"), ("cn", "Cn"), ("cx", "Cx")]:
        c = tb["cells"][k]
        add(f"Tb{nm}Mean", f"{c['mean']:.1f}", T_SRC, f"{k}: mean score")
        if k != "f1":
            add(f"Tb{nm}Gain", f"+{c['gain_vs_f1']:.1f}", T_SRC, f"{k}: mean gain over span F1")
            add(f"Tb{nm}GainLo", f"+{c['gain_ci'][0]:.1f}", T_SRC, f"{k}: gain 95% low")
            add(f"Tb{nm}GainHi", f"+{c['gain_ci'][1]:.1f}", T_SRC, f"{k}: gain 95% high")
            add(f"Tb{nm}Tau", f"{c['tau_vs_f1']:.2f}", T_SRC, f"{k}: Kendall tau with span F1")
            add(f"Tb{nm}Moved", str(c["moved_vs_f1"]), T_SRC, f"{k}: models moving MOVE_THRESH+ places")
    for k, nm in [("language_given_long", "LangLong"), ("length_given_either_language", "LenEither")]:
        add(f"Tb{nm}Gain", f"+{tb['effects'][k]['gain']:.1f}", T_SRC, f"{k}: mean gain")
    add("TbInteraction", f"+{tb['interaction']:.1f}", T_SRC, "interaction: language effect with minus without length credit")
    eo = tb["english_only"]
    add("TbEnGain", f"+{eo['length_gain']:.1f}", T_SRC, "English-only MLQA: containment minus span F1")
    add("TbEnTau", f"{eo['tau']:.2f}", T_SRC, "English-only MLQA: tau(span F1, containment)")
    add("TbEnMoved", str(eo["moved"]), T_SRC, "English-only MLQA: models moving")
    assert all(tb["cells"][k]["gain_vs_f1"] > 0 for k in ("sa", "cn", "cx")) and tb["interaction"] > 0
    for k, kn in [("cx_first", "First"), ("cx_min2", "MinTwo")]:
        add(f"TbCx{kn}Gain", f"+{tb[k]['gain_vs_f1']:.1f}", T_SRC, f"{k}: mean gain over span F1")
        add(f"TbCx{kn}Tau", f"{tb[k]['tau_vs_f1']:.2f}", T_SRC, f"{k}: tau with span F1")
        add(f"TbCx{kn}TauCx", f"{tb[k]['tau_vs_cx']:.2f}", T_SRC, f"{k}: tau with the uncapped content credit")
    add("TbMaxHalfWidth", f"{max((c['gain_ci'][1] - c['gain_ci'][0]) / 2 for c in tb['cells'].values() if 'gain_ci' in c):.1f}",
        T_SRC, "largest 95% half-width of any 2x2 gain")
    add("TbLangLenRatio", f"{tb['cells']['sa']['gain_vs_f1'] / tb['cells']['cn']['gain_vs_f1']:.1f}", T_SRC,
        "language-credit gain / length-credit gain (single-credit cells)")
    # nested content credit and the recommended default (analysis/two_by_two.py)
    for k, kn in [("cn", "Cn"), ("cx", "Cx")]:
        add(f"TbNest{kn}Gain", f"+{tb['nested'][k]['gain_vs_f1']:.1f}", T_SRC, f"nested max(F1-cell, {k}): gain over span F1")
        add(f"TbNest{kn}Tau", f"{tb['nested'][k]['tau_vs_f1']:.2f}", T_SRC, f"nested {k}: tau with span F1")
    add("TbNestInteraction", f"+{tb['nested']['interaction']:.1f}", T_SRC, "nested cells: interaction")
    add("TbDefaultGain", f"+{tb['default']['gain_vs_f1']:.1f}", T_SRC, "default max(EL F1, capped content credit): gain over span F1")
    add("TbDefaultTau", f"{tb['default']['tau_vs_f1']:.2f}", T_SRC, "default: tau with span F1")
    add("TbDefaultMoved", str(tb["default"]["moved_vs_f1"]), T_SRC, "default: models moving")
    assert tb["nested"]["interaction"] > tb["interaction"]
    # model-level validation and per-output precision/recall (analysis/human_model_level.py)
    ml = json.load(open(ROOT / "metrics" / "human_model_level.json"))
    M_SRC = "metrics/human_model_level.json (analysis/human_model_level.py; not preregistered)"
    add("MlModelsN", str(ml["n_models"]), M_SRC, "models in the model-level validation")
    add("MlItemsN", str(ml["n_items"]), M_SRC, "human-evaluation items")
    add("MlAnswersN", f"{ml['n_answers']:,}", M_SRC, "model answers (model x item)")
    add("MlLabelledPct", f"{ml['pct_labelled']:.0f}", M_SRC, "% of model answers with their own human label")
    add("MlAgreeWrongPct", f"{ml['agree_wrong_rate']:.0f}", M_SRC, "% of labelled outputs every score rejects judged correct")
    names = {"f1": "F", "span": "Span", "sa": "Sa", "cont": "Cont", "cont_fixed": "ContFix", "default": "Default", "judge": "Judge"}
    for blk, bn in [("main", ""), ("strict_4_only", "Strict"), ("agree_wrong_zero", "AwZero"), ("disputed_labelled_only", "Disp")]:
        t = ml[blk]["tau_vs_human"]
        for k, kn in list(names.items()) + [("cont_minus_f1", "ContMinusF"), ("default_minus_f1", "DefaultMinusF"),
                                            ("sa_minus_f1", "SaMinusF"), ("cont_fixed_minus_f1", "ContFixMinusF")]:
            sign = "+" if k.endswith("minus_f1") and t[k]["estimate"] >= 0 else ""
            add(f"Ml{bn}Tau{kn}", f"{sign}{t[k]['estimate']:.2f}", M_SRC, f"{blk}: tau(human per-model accuracy, {k})")
            if blk == "main" or k.endswith("minus_f1"):
                add(f"Ml{bn}Tau{kn}Lo", f"{t[k]['ci'][0]:.2f}", M_SRC, f"{blk}: {k} 95% low")
                add(f"Ml{bn}Tau{kn}Hi", f"{t[k]['ci'][1]:.2f}", M_SRC, f"{blk}: {k} 95% high")
    sens = [ml[b]["tau_vs_human"]["default_minus_f1"]["estimate"] for b in ("main", "strict_4_only", "agree_wrong_zero")]
    add("MlDefaultMinusFMin", f"+{min(sens):.2f}", M_SRC, "smallest default-minus-span tau gain over main and two sensitivity checks")
    add("MlDefaultMinusFMax", f"+{max(sens):.2f}", M_SRC, "largest default-minus-span tau gain over main and two sensitivity checks")
    assert all(ml[b]["tau_vs_human"][k]["ci"][0] > 0 for b in ("main", "strict_4_only", "agree_wrong_zero")
               for k in ("cont_minus_f1", "default_minus_f1"))
    for k, kn in [("span", "Span"), ("sa", "Sa"), ("cont", "Cont"), ("cont_fixed", "ContFix"), ("default", "Default"), ("judge", "Judge")]:
        v = ml["main"]["precision_recall"][k]
        for m, mn in [("precision", "Prec"), ("recall", "Rec")]:
            add(f"HeOut{kn}{mn}", f"{v[m]['estimate']:.0f}", M_SRC, f"per model output: {k} {m} vs humans (%)")
            add(f"HeOut{kn}{mn}Lo", f"{v[m]['ci'][0]:.0f}", M_SRC, f"per model output: {k} {m} 95% low")
            add(f"HeOut{kn}{mn}Hi", f"{v[m]['ci'][1]:.0f}", M_SRC, f"per model output: {k} {m} 95% high")
    for k, kn in [("sa", "Sa"), ("default", "Default")]:
        v = ml["main"]["precision_recall"][k]
        add(f"HeOut{kn}AddedPrec", f"{v['added_precision']['estimate']:.0f}", M_SRC, f"{k}: % of outputs it adds beyond span F1 judged correct")
        add(f"HeOut{kn}AddedPrecLo", f"{v['added_precision']['ci'][0]:.0f}", M_SRC, f"{k}: added-credit precision 95% low")
        add(f"HeOut{kn}AddedPrecHi", f"{v['added_precision']['ci'][1]:.0f}", M_SRC, f"{k}: added-credit precision 95% high")
        add(f"HeOut{kn}AddedShare", f"{v['added_share']['estimate']:.0f}", M_SRC, f"{k}: % of outputs it adds beyond span F1")
    for blk, bn in [("stratum_means_only", "StratOnly"), ("no_labels", "NoLab")]:
        for k, kn in [("f1", "F"), ("default", "Default")]:
            add(f"Ml{bn}Tau{kn}", f"{ml[blk][k]:.2f}", M_SRC, f"{blk}: tau(per-model value, {k})")
    add("HeOutSpanRecQuarter", "a quarter" if 22.5 <= ml["main"]["precision_recall"]["span"]["recall"]["estimate"] < 27.5 else "UNEXPECTED",
        M_SRC, "span F1 recall in words (asserted 22.5-27.5%)")
    assert 22.5 <= ml["main"]["precision_recall"]["span"]["recall"]["estimate"] < 27.5
    add("MlBaseRate", f"{ml['base_rate']:.0f}", M_SRC, "% of model outputs annotators judge correct (population-weighted)")
    for cap, cn in [("none", "None"), ("150", "OneFifty"), ("100", "Hundred"), ("60", "Sixty"), ("40", "Forty")]:
        v = ml["length_caps"][cap]
        add(f"MlCap{cn}Prec", f"{v['precision']:.0f}", M_SRC, f"EL+CC with length cap {cap}: precision (%)")
        add(f"MlCap{cn}Rec", f"{v['recall']:.0f}", M_SRC, f"EL+CC with length cap {cap}: recall (%)")
    # few-shot control (analysis/fewshot_harness.py)
    fsj = json.load(open(ROOT / "metrics" / "fewshot_harness.json"))
    F_SRC = "metrics/fewshot_harness.json (analysis/fewshot_harness.py; not preregistered)"
    assert fsj["n_models"] == ml["n_models"] and not fsj["missing"]
    for st, sn in [("zero_shot", "Zs"), ("three_shot", "Fs")]:
        for k, kn in [("f1", "F"), ("el", "El"), ("default", "Default"), ("english", "Eng")]:
            add(f"Fs{sn}Mean{kn}", f"{fsj['mean'][st][k]:.1f}" if k != "english" else f"{fsj['mean'][st][k]:.0f}", F_SRC,
                f"{st}: pool mean {k}")
        add(f"Fs{sn}Len", f"{fsj['mean'][st]['length']:.0f}", F_SRC, f"{st}: mean answer length (characters)")
        add(f"Fs{sn}Gain", f"+{fsj['gain_default_minus_f1'][st]:.1f}", F_SRC, f"{st}: EL+CC minus span F1")
    add("FsTauFsZsF", f"{fsj['tau']['fs_f1_vs_zs_f1']:.2f}", F_SRC, "tau(3-shot span F1, zero-shot span F1)")
    th = fsj["tau_vs_human"]
    for k, kn in [("zs_f1", "ZsF"), ("zs_default", "ZsDefault"), ("fs_f1", "FsF"), ("fs_el", "FsEl"), ("fs_default", "FsDefault")]:
        add(f"FsHumTau{kn}", f"{th[k]:.2f}", F_SRC, f"tau with human per-model accuracy: {k} (full test set)")
    add("FsHumDiffLo", f"{th['fs_default_minus_fs_f1_ci'][0]:.2f}", F_SRC, "3-shot EL+CC minus 3-shot span F1 tau: 95% low (model bootstrap)")
    add("FsHumDiffHi", f"{th['fs_default_minus_fs_f1_ci'][1]:.2f}", F_SRC, "3-shot EL+CC minus 3-shot span F1 tau: 95% high")
    assert th["fs_default_minus_fs_f1_ci"][0] > 0
    # gaming baselines (analysis/content_credit_gaming.py)
    gm = json.load(open(ROOT / "metrics" / "content_credit_gaming.json"))
    G_SRC = "metrics/content_credit_gaming.json (analysis/content_credit_gaming.py; not preregistered)"
    for b, bn in [("passage", "Passage"), ("first_sentence", "FirstSent"), ("random_sentence", "RandSent")]:
        for k, kn in [("f1", "F"), ("el", "El"), ("cx", "Cx"), ("cx_capped", "Cap"), ("default", "Default")]:
            add(f"Gm{bn}{kn}", f"{gm['baselines'][b][k]:.1f}", G_SRC, f"pseudo-answer {b}: {k} (%)")
    for k, kn in [("f1", "F"), ("el", "El"), ("cx", "Cx"), ("cx_capped", "Cap"), ("default", "Default")]:
        add(f"GmModels{kn}", f"{gm['models']['mean'][k]:.1f}", G_SRC, f"model answers, pool mean: {k} (%)")
    # closed-book floor for the Gorodissky rerun (analysis/sem2025_closedbook.py)
    cb = json.load(open(ROOT / "metrics" / "sem2025_closedbook.json"))
    C_SRC = "metrics/sem2025_closedbook.json (analysis/sem2025_closedbook.py; not preregistered)"
    for m, mn in [("bloomz", "Bloomz"), ("aya23_8b", "AyaTwentyThree"), ("gemma2_9b_base", "Gemma"), ("mistral_nemo", "Nemo")]:
        for k, kn in [("f1", "F"), ("sa", "Sa")]:
            v = cb["models"][m][k]
            add(f"SemCb{mn}Adj{kn}", f"{v['adjusted_gap']:+.1f}", C_SRC, f"{m}: floor-adjusted gap under {k}")
            add(f"SemCb{mn}Gap{kn}", f"{v['cb_gap']:+.1f}", C_SRC, f"{m}: closed-book gap under {k}")
    g = cb["models"]["gemma2_9b_base"]
    add("SemCbGemmaAdjClosedPct", f"{100 * (1 - g['sa']['adjusted_gap'] / g['f1']['adjusted_gap']):.0f}", C_SRC,
        "Gemma-2 base: % of the floor-adjusted F1 gap removed by EL credit")
    add("SemCbMaxLevelSa", f"{cb['max_cb_level_sa']:.1f}", C_SRC, "highest closed-book EL F1 on either side, any model")
    assert all(cb["models"][m]["sa"]["cb_gap"] < 1 for m in cb["models"]), "closed-book EL credit should not favour EC"
    ZHS =ROOT / "metrics" / "human_zh_native_summary.json"
    zh = json.load(open(ZHS))
    Z_SRC = "metrics/human_zh_native_summary.json (human_eval/analyze_zh_native.py, frozen)"
    tc = zh["translation_check"]
    add("HeZhReadersN", str(len(zh["native_readers"])), Z_SRC, "native Chinese readers")
    add("HeZhAnswersN", str(zh["n_answers"]), Z_SRC, "Chinese-passage answers with native labels")
    for nm, part in [("All", "all"), ("Script", "chinese_script_answers")]:
        add(f"HeZh{nm}N", str(tc[part]["n"]), Z_SRC, f"answers labelled by both groups ({part})")
        add(f"HeZh{nm}Agree", f"{tc[part]['pct_agree']:.1f}", Z_SRC, f"% native vs English-annotator agreement ({part})")
        add(f"HeZh{nm}Kappa", f"{tc[part]['cohen_kappa']:.2f}", Z_SRC, f"Cohen's kappa native vs English ({part})")
        add(f"HeZh{nm}NativeCorrect", f"{tc[part]['pct_correct_native']:.1f}", Z_SRC, f"% judged correct by natives ({part})")
        add(f"HeZh{nm}EnglishCorrect", f"{tc[part]['pct_correct_english']:.1f}", Z_SRC, f"% judged correct by English annotators ({part})")
    for nm, k in [("ZhOneDiff", "H1_diff"), ("ZhTwoDiff", "H2_diff"), ("ZhTwoSa", "H2_sa")]:
        v = zh["replication"][k]
        add("He" + nm, f"{v['estimate']:.1f}", Z_SRC, f"Chinese, native labels: {k}")
        add("He" + nm + "Lo", f"{v['ci'][0]:.1f}", Z_SRC, f"Chinese, native labels: {k} 95% low")
        add("He" + nm + "Hi", f"{v['ci'][1]:.1f}", Z_SRC, f"Chinese, native labels: {k} 95% high")

AFQ = ROOT / "metrics" / "afriqa_summary.json"
if AFQ.exists():
    aq = json.load(open(AFQ))
    A_SRC = "metrics/afriqa_summary.json (analysis/afriqa_analysis.py)"
    assert len({r["n"] for r in aq.values()}) == 1, "AfriQA models must share the item set"
    add("AfriqaModelsN", str(len(aq)), A_SRC, "open models run on the harness AfriQA task (pilot)")
    add("AfriqaItemsN", f"{next(iter(aq.values()))['n']:,}", A_SRC, "AfriQA test items (gold passages), nine languages")
    add("AfriqaLangN", str(len(next(iter(aq.values()))["per_lang"])), A_SRC, "AfriQA question languages")
    add("AfriqaGainMax", f"{max(r['gain'] for r in aq.values()):.1f}", A_SRC,
        "largest SA F1 minus span F1 over the AfriQA models")
    add("AfriqaLangOutMax", f"{max(r['lang_output_pct'] for r in aq.values()):.0f}", A_SRC,
        "largest % of answers matching the question-language reference better (items whose references differ)")
    add("AfriqaFormGapMax", f"{max(r['contains'] - r['f1'] for r in aq.values()):.0f}", A_SRC,
        "largest containment minus span F1 over the AfriQA models")

SEMB = ROOT / "metrics" / "sem2025_backend.json"
if SEMB.exists():
    sb = json.load(open(SEMB))
    B_SRC = "metrics/sem2025_backend.json (analysis/sem2025_backend.py)"
    assert sb["mistral_nemo"]["n_items"] == sb["gemma2_it"]["n_items"]
    assert sb["mistral_nemo"]["n_directions"] == sb["gemma2_it"]["n_directions"]
    add("SemBackendItemsN", str(sb["mistral_nemo"]["n_items"]), B_SRC, "items per direction in the HF float16 check")
    add("SemBackendDirN", str(sb["mistral_nemo"]["n_directions"]), B_SRC, "directions in the HF float16 check")
    add("SemBackendIdentMin", f"{min(r['identical_min'] for r in sb.values()):.0f}", B_SRC,
        "lowest per-direction % identical outputs, HF float16 vs our vLLM (Mistral-Nemo, Gemma-2-it)")
    add("SemBackendFDiffMax", f"{max(r['f1_diff_max'] for r in sb.values()):.1f}", B_SRC,
        "largest per-direction |HasAns F1 difference|, HF float16 vs our vLLM")

# --------------------------------------------------------------------------- systematic search for exposed conclusions
SURV = ROOT / "metrics" / "survey_summary.json"
if SURV.exists():
    sv = json.load(open(SURV))
    V_SRC = "metrics/survey_summary.json (analysis/survey_stats.py)"
    for key, name, desc in [
            ("n_records", "SurveyRecordsN", "OpenAlex works citing MLQA, XQuAD or XOR QA"),
            ("year_min", "SurveyYearMin", "first publication year searched"),
            ("n_screened", "SurveyScreenedN", "records passing the keyword screen"),
            ("n_duplicates", "SurveyDupN", "duplicate records among the screened"),
            ("n_first_pass", "SurveyFirstPassN", "full-text candidates, first pass"),
            ("n_second_pass", "SurveySecondPassN", "full-text candidates added by the audit of exclusions"),
            ("n_candidates", "SurveyCandidatesN", "full-text candidates"),
            ("n_no_fulltext", "SurveyNoTextN", "candidates without an open full text"),
            ("n_read", "SurveyReadN", "candidates read in full"),
            ("n_ineligible", "SurveyIneligibleN", "read candidates failing E1-E3"),
            ("n_eligible", "SurveyEligibleN", "eligible papers"),
            ("n_handled", "SurveyHandledN", "eligible papers that require, measure, credit or translate the answer language"),
            ("n_unhandled", "SurveyUnhandledN", "eligible papers with no answer-language handling found")]:
        add(name, str(sv[key]) if key == "year_min" else f"{sv[key]:,}", V_SRC, desc)
    for key, name in [("confirmed", "Confirmed"), ("plausible_strong", "PlausibleStrong"),
                      ("plausible_minor", "PlausibleMinor"), ("no_hidden", "Acknowledged"),
                      ("no_direction", "NoDirection"), ("no", "NotAtRisk")]:
        add(f"Survey{name}N", str(sv["at_risk"][key]), V_SRC, f"eligible papers coded {key}")
    add("SurveyPlausibleN", str(sv["at_risk"]["plausible_strong"] + sv["at_risk"]["plausible_minor"]), V_SRC,
        "eligible papers coded plausible (strong or minor)")
    add("SurveySafeN", str(sv["at_risk"]["no"] + sv["at_risk"]["no_hidden"] + sv["at_risk"]["no_direction"]), V_SRC,
        "eligible papers whose conclusions the artifact cannot produce or that state it themselves")

# --------------------------------------------------------------------------- Thai segmenter robustness
# The transfer residuals depend on how Thai is scored: re-score only the Thai rows with PyThaiNLP's
# dictionary longest-matching segmenter and with Thai characters as tokens (an earlier draft's method),
# and recompute without Thai at all.
def resid_vs_matched(mdl, langs):
    diffs, cls = [], []
    for a_ in ["ar_sft", "zh_sft"]:
        for l in langs:
            if a_ != f"{l}_sft":
                diffs.append(S[(mdl, a_)][l]["sa"] - S[(mdl, "en_matched")][l]["sa"])
                cls.append(S[(mdl, "en_matched")][l]["cl"])
    m_, lo, hi = cluster_boot(diffs, cls)
    return m_, lo, hi, ar_test(diffs, cls)


def rescore_thai(engine):
    global THAI_ENGINE
    THAI_ENGINE = engine
    for k in S:
        T = S[k]["th"]
        nat = np.array([max(nat_f1(r["pred"], g, "th") for g in XQ["th"][r["idx"]]["answers"]["text"]) for r in T["rows"]])
        T["nat"], T["sa"] = nat, np.maximum(nat, T["eng_f1"])
    THAI_ENGINE = "newmm"


# own random streams, so code added above cannot shift these bootstrap/AR draws
RNG, SIG_RNG = np.random.default_rng(31), np.random.default_rng(32)
_saved = {k: (S[k]["th"]["nat"].copy(), S[k]["th"]["sa"].copy()) for k in S}
FAMS = [m for m in ["llama", "gemma", "mistral"] if m in ACTIVE]
for engine, tag in [("longest", "ThaiAlt"), ("char", "ThaiChar")]:
    rescore_thai(engine)
    if engine == "longest":
        gn, ga = gap(("llama", "en_sft"), "nat"), gap(("llama", "en_sft"), "sa")
        add("ThaiAltLlamaEnSftGapClosedEngPct", f"{100 * (1 - ga / gn):.0f}", src(("llama", "en_sft")),
            f"llama en_sft: % of native gap removed by English credit, Thai segmented with 'longest' (unrounded {100 * (1 - ga / gn):.3f})")
    res = {m: resid_vs_matched(m, NONLATIN) for m in FAMS}
    for m, (m_, lo, hi, p_) in res.items():
        add(f"{tag}{camel(m)}TransferVsMatchedSa", f"{m_:+.1f}", src((m, "ar_sft"), (m, "zh_sft"), (m, "en_matched")),
            f"{m}: ar/zh-SFT minus matched en-SFT, SA, Thai scored with '{engine}' (unrounded {m_:+.4f})")
        add(f"{tag}{camel(m)}TransferVsMatchedSaArP", fmt_p(p_), "derived", f"{m}: AR p, unadjusted, Thai '{engine}'")
    add(f"{tag}TransferVsMatchedMin", f"{min(r[0] for r in res.values()):.0f}", "derived", f"smallest residual, Thai '{engine}'")
    add(f"{tag}TransferVsMatchedMax", f"{max(r[0] for r in res.values()):.0f}", "derived", f"largest residual, Thai '{engine}'")
    for k, (n_, s_) in _saved.items():
        S[k]["th"]["nat"], S[k]["th"]["sa"] = n_.copy(), s_.copy()
# without Thai: residuals over ar/zh/hi only, Holm over the three families
res = {m: resid_vs_matched(m, ["ar", "zh", "hi"]) for m in FAMS}
order = sorted(res, key=lambda m: res[m][3])
holm, run = {}, 0.0
for r_, m in enumerate(order):
    run = max(run, min(1.0, (len(order) - r_) * res[m][3]))
    holm[m] = run
for m, (m_, lo, hi, p_) in res.items():
    s_ = src((m, "ar_sft"), (m, "zh_sft"), (m, "en_matched"))
    add(f"NoThai{camel(m)}TransferVsMatchedSa", f"{m_:+.1f}", s_, f"{m}: residual vs matched, ar/zh/hi targets only")
    add(f"NoThai{camel(m)}TransferVsMatchedSaLo", f"{lo:+.1f}", s_, "CI low")
    add(f"NoThai{camel(m)}TransferVsMatchedSaHi", f"{hi:+.1f}", s_, "CI high")
    add(f"NoThai{camel(m)}TransferVsMatchedSaArPHolm", fmt_p(holm[m]), "derived", f"{m}: AR p, Holm over the three families, no Thai")
add("NoThaiHolmMin", fmt_p(min(holm.values())), "derived", "smallest Holm-adjusted p of the no-Thai residuals")

# --------------------------------------------------------------------------- training-seed replicates
# Each adapter in the main results is trained once (seed 42). phaseAA retrains en-SFT, the matched English
# adapter, ar-SFT and zh-SFT with seeds 1 and 2 and evaluates them on the same haystacks. Per seed we
# recompute the transfer residual (ar/zh-SFT minus matched English, SA F1, off-diagonal non-Latin
# languages) and the en-SFT share of the native gap removed by English credit; we then average each
# item's difference over the three seeds and bootstrap that.
def seed_key(mdl, cond, sd):
    return (mdl, cond) if sd == 42 else (mdl, f"{cond}_{SEED_NAME[sd].lower()}")


def resid_parts(mdl, sd, ref):
    diffs, cls = [], []
    for a_ in ["ar_sft", "zh_sft"]:
        for l in NONLATIN:
            if a_ == f"{l}_sft":
                continue
            A, B = S[seed_key(mdl, ref, sd)][l], S[seed_key(mdl, a_, sd)][l]
            assert A["keys"] == B["keys"], f"unpaired seeds {mdl} {a_} {l} {sd}"
            diffs.append(B["sa"] - A["sa"])
            cls.append(A["cl"])
    return diffs, cls


SEEDS_ALL = [42, 1, 2]
_sd_all = []
RNG, SIG_RNG = np.random.default_rng(41), np.random.default_rng(42)   # own streams (see Thai section)
# Mistral seeds come from the legacy training stack (phaseAC); see the FILES comment
for mdl in ["llama", "gemma", "mistral"]:
    if mdl not in ACTIVE or any(seed_key(mdl, c, sd) not in S for c in ["en_matched", "ar_sft", "zh_sft", "en_sft"]
                                for sd in SEEDS_ALL):
        continue
    srcs = src(*[seed_key(mdl, c, sd) for c in ["en_matched", "ar_sft", "zh_sft"] for sd in SEEDS_ALL])
    for ref, tag in [("en_matched", "VsMatched"), ("en_sft", "VsEnSft")]:
        per_seed = {}
        for sd in SEEDS_ALL:
            d_, c_ = resid_parts(mdl, sd, ref)
            per_seed[sd] = float(np.concatenate(d_).mean())
            if sd != 42:
                add(f"Seed{camel(mdl)}Transfer{tag}Sa{SEED_NAME[sd]}", f"{per_seed[sd]:+.1f}", srcs,
                    f"{mdl}: ar/zh-SFT minus {ref}, SA, off-diagonal, training seed {sd}")
        avg = [np.mean([resid_parts(mdl, sd, ref)[0][i] for sd in SEEDS_ALL], axis=0)
               for i in range(len(resid_parts(mdl, 42, ref)[0]))]
        m_, lo, hi = cluster_boot(avg, resid_parts(mdl, 42, ref)[1])
        p_ = ar_test(avg, resid_parts(mdl, 42, ref)[1])
        add(f"Seed{camel(mdl)}Transfer{tag}Sa", f"{m_:+.1f}", srcs, f"{mdl}: {ref} residual averaged over seeds 42/1/2")
        add(f"Seed{camel(mdl)}Transfer{tag}SaLo", f"{lo:+.1f}", srcs, "CI low (paragraph bootstrap of seed-averaged diffs)")
        add(f"Seed{camel(mdl)}Transfer{tag}SaHi", f"{hi:+.1f}", srcs, "CI high")
        add(f"Seed{camel(mdl)}Transfer{tag}SaArP", fmt_p(p_), srcs, "AR p (paragraph sign flips), seed-averaged, unadjusted")
        add(f"Seed{camel(mdl)}Transfer{tag}SaMin", f"{min(per_seed.values()):+.1f}", srcs, "smallest single-seed residual")
        add(f"Seed{camel(mdl)}Transfer{tag}SaMax", f"{max(per_seed.values()):+.1f}", srcs, "largest single-seed residual")
        if ref == "en_matched":
            _sd_all.append(float(np.std(list(per_seed.values()), ddof=1)))
    shares = []
    for sd in SEEDS_ALL:
        k = seed_key(mdl, "en_sft", sd)
        shares.append(100 * (1 - gap(k, "sa") / gap(k, "nat")))
    add(f"Seed{camel(mdl)}EnSftGapClosedEngPctMin", f"{min(shares):.0f}", srcs, f"{mdl}: en-SFT share removed, min over seeds")
    add(f"Seed{camel(mdl)}EnSftGapClosedEngPctRange",
        f"{min(shares):.0f}" if f"{min(shares):.0f}" == f"{max(shares):.0f}" else f"{min(shares):.0f}--{max(shares):.0f}",
        srcs, f"{mdl}: en-SFT share removed over seeds, as a range (single value if all seeds agree)")
    add(f"Seed{camel(mdl)}EnSftGapClosedEngPctMax", f"{max(shares):.0f}", srcs, f"{mdl}: en-SFT share removed, max over seeds")
if _sd_all:
    add("SeedResidSdMax", f"{max(_sd_all):.1f}", "derived", "largest across-seed SD of the matched residual (Llama, Gemma)")

# --------------------------------------------------------------------------- Mistral legacy-stack check
# Seed 42 retrained in the legacy stack should reproduce the original Mistral adapters: largest absolute
# difference in mean SA F1 (non-Latin and Latin haystacks) between retrained and original en-SFT / ar-SFT
_d = [abs(group_mean(("mistral", f"{c}_legacy"), g, "sa") - group_mean(("mistral", c), g, "sa"))
      for c in ["en_sft", "ar_sft"] for g in [NONLATIN, LATIN]]
add("MistralLegacyMaxDiff", f"{max(_d):.1f}", src(("mistral", "en_sft_legacy"), ("mistral", "ar_sft_legacy")),
    "largest |legacy seed-42 retrain - original| mean SA F1, Mistral en-SFT/ar-SFT, non-Latin and Latin")

# --------------------------------------------------------------------------- persona round 3 analyses
RNG3 = np.random.default_rng(51)   # own stream: nothing above can shift these draws


def boot_mean_draws(diffs, clusters, n=N_BOOT):
    """Paragraph-clustered bootstrap draws of the mean difference (same scheme as cluster_boot)."""
    d, c = np.concatenate(diffs), np.concatenate(clusters)
    ids = np.unique(c)
    sums = np.array([d[c == i].sum() for i in ids])
    cnts = np.array([(c == i).sum() for i in ids])
    picks = RNG3.integers(0, len(ids), (n, len(ids)))
    return float(d.mean()), sums[picks].sum(1) / cnts[picks].sum(1)


# A1. Transfer residual vs matched English adapters as an equivalence bound: the smallest margin M for
# which a TOST at alpha = 0.05 declares equivalence within +-M, i.e. max(|5th|, |95th| percentile) of the
# paragraph bootstrap. Also the spread over individual (adapter, test language) pairs.
_bounds, _pairs = {}, []
for mdl in ["llama", "gemma", "mistral"]:
    if mdl not in ACTIVE:
        continue
    d_, c_ = resid_parts(mdl, 42, "en_matched")
    m_, draws = boot_mean_draws(d_, c_)
    lo5, hi95 = np.percentile(draws, [5, 95])
    _bounds[mdl] = max(abs(lo5), abs(hi95))
    s_ = src((mdl, "ar_sft"), (mdl, "zh_sft"), (mdl, "en_matched"))
    add(f"{camel(mdl)}TransferVsMatchedSaEqBound", f"{_bounds[mdl]:.1f}", s_,
        f"{mdl}: smallest TOST equivalence margin (alpha 0.05) for the residual vs matched English")
    # seed-averaged version
    if all(seed_key(mdl, c, sd) in S for c in ["en_matched", "ar_sft", "zh_sft"] for sd in SEEDS_ALL):
        parts = [resid_parts(mdl, sd, "en_matched") for sd in SEEDS_ALL]
        avg = [np.mean([p_[0][i] for p_ in parts], axis=0) for i in range(len(parts[0][0]))]
        _, draws_s = boot_mean_draws(avg, parts[0][1])
        lo5s, hi95s = np.percentile(draws_s, [5, 95])
        add(f"Seed{camel(mdl)}TransferVsMatchedSaEqBound", f"{max(abs(lo5s), abs(hi95s)):.1f}", s_,
            f"{mdl}: TOST equivalence margin, seed-averaged residual")
    for a_ in ["ar_sft", "zh_sft"]:
        for l in NONLATIN:
            if a_ != f"{l}_sft":
                _pairs.append((mdl, a_, l, float((S[(mdl, a_)][l]["sa"] - S[(mdl, "en_matched")][l]["sa"]).mean())))
add("TransferEqBoundMax", f"{max(_bounds.values()):.1f}", "derived", "largest per-family TOST margin, residual vs matched")
add("TransferEqBoundMin", f"{min(_bounds.values()):.1f}", "derived", "smallest per-family TOST margin, residual vs matched")
lp = [x[3] for x in _pairs if x[0] == "llama"]
add("LlamaTransferPairMin", f"{min(lp):+.1f}", "derived", "llama: smallest (adapter, language) residual vs matched, SA")
add("LlamaTransferPairMax", f"{max(lp):+.1f}", "derived", "llama: largest (adapter, language) residual vs matched, SA")
add("TransferPairMin", f"{min(x[3] for x in _pairs):+.1f}", "derived", "all families: smallest pair residual vs matched")
add("TransferPairMax", f"{max(x[3] for x in _pairs):+.1f}", "derived", "all families: largest pair residual vs matched")

# A2. Seed means of the English-credit share of the native gap (headline shares are seed 42)
for mdl in ["llama", "gemma", "mistral"]:
    ks = [seed_key(mdl, "en_sft", sd) for sd in SEEDS_ALL]
    if all(k in S for k in ks):
        sh = [100 * (1 - gap(k, "sa") / gap(k, "nat")) for k in ks]
        add(f"Seed{camel(mdl)}EnSftGapClosedEngPctMean", f"{np.mean(sh):.0f}", src(*ks),
            f"{mdl}: en-SFT share of native gap removed by English credit, mean over seeds 42/1/2")

# A3. Floor-adjusted share: compare needle contributions (with needle minus needle-absent) under native
# and SA F1, and count how many answers rescued by English credit the model also gives without the needle.
for mdl, cond in [("llama", "en_sft"), ("llama", "base")]:
    kw, ka = (mdl, cond), (mdl, f"{cond}_absent")
    if kw not in S or ka not in S:
        continue
    cn = {l: mean(kw, l, "nat") - mean(ka, l, "nat") for l in LANGS}
    cs_ = {l: mean(kw, l, "sa") - mean(ka, l, "sa") for l in LANGS}
    gn_ = np.mean([cn[l] for l in LATIN]) - np.mean([cn[l] for l in NONLATIN])
    gs_ = np.mean([cs_[l] for l in LATIN]) - np.mean([cs_[l] for l in NONLATIN])
    b = f"{camel(mdl)}{camel(cond)}"
    add(f"{b}ContribGapNat", f1(gn_), src(kw, ka), f"{mdl} {cond}: needle-contribution gap under native F1")
    add(f"{b}FloorAdjClosedEngPct", f"{100 * (1 - gs_ / gn_):.0f}", src(kw, ka),
        f"{mdl} {cond}: % of the native needle-contribution gap removed by English credit (floor-adjusted share)")
    resc, also = 0, 0
    for l in NONLATIN:
        W, A = S[kw][l], S[ka][l]
        assert W["keys"] == A["keys"], f"unpaired absent {mdl} {cond} {l}"
        r = (W["nat"] < THRESH) & (W["sa"] >= THRESH)
        resc += int(r.sum())
        also += int((r & (A["sa"] >= THRESH)).sum())
    add(f"{b}RescuedN", f"{resc}", src(kw), f"{mdl} {cond}: non-Latin answers rescued by English credit (native<50, SA>=50)")
    add(f"{b}RescuedAlsoAbsentPct", f"{100 * also / resc:.0f}", src(kw, ka),
        f"{mdl} {cond}: % of rescued answers whose paired needle-absent item is also SA-correct (recall-explainable)")

# --------------------------------------------------------------------------- held-out adapters, all families; adapter floors
RNG4 = np.random.default_rng(61)
_ho_bounds = {}
for mdl in ["llama", "gemma", "mistral"]:
    keys_ = [(mdl, "ar_sft_ho"), (mdl, "zh_sft_ho"), (mdl, "en_matched_ho")]
    if not all(k in S for k in keys_):
        continue
    diffs, cls = [], []
    for a_, own in [("ar_sft_ho", "ar"), ("zh_sft_ho", "zh")]:
        for l in NONLATIN:
            if l != own:
                A, B = S[(mdl, "en_matched_ho")][l], S[(mdl, a_)][l]
                assert A["keys"] == B["keys"], f"unpaired held-out {mdl} {a_} {l}"
                diffs.append(B["sa"] - A["sa"]); cls.append(A["cl"])
    d_, c_ = np.concatenate(diffs), np.concatenate(cls)
    ids_ = np.unique(c_)
    sums_ = np.array([d_[c_ == i].sum() for i in ids_]); cnts_ = np.array([(c_ == i).sum() for i in ids_])
    picks_ = RNG4.integers(0, len(ids_), (N_BOOT, len(ids_)))
    draws_ = sums_[picks_].sum(1) / cnts_[picks_].sum(1)
    lo, hi = np.percentile(draws_, [2.5, 97.5]); lo5, hi95 = np.percentile(draws_, [5, 95])
    s_ = src(*keys_)
    b = f"Ho{camel(mdl)}TransferVsMatchedSa"
    add(b, f"{d_.mean():+.1f}", s_, f"{mdl}: held-out ar/zh-SFT minus held-out matched English, SA, off-diagonal")
    add(f"{b}Lo", f"{lo:+.1f}", s_, "CI low"); add(f"{b}Hi", f"{hi:+.1f}", s_, "CI high")
    add(f"{b}EqBound", f"{max(abs(lo5), abs(hi95)):.1f}", s_, "TOST equivalence margin (alpha 0.05)")
    _ho_bounds[mdl] = (d_.mean(), max(abs(lo5), abs(hi95)))
    _ho_pairs = globals().setdefault("_ho_pairs", [])
    for a_, own in [("ar_sft_ho", "ar"), ("zh_sft_ho", "zh")]:
        for l in NONLATIN:
            if l != own:
                _ho_pairs.append(float((S[(mdl, a_)][l]["sa"] - S[(mdl, "en_matched_ho")][l]["sa"]).mean()))
    dstd = np.concatenate([S[(mdl, a_)][l]["std"] - S[(mdl, "en_matched_ho")][l]["std"]
                           for a_, own in [("ar_sft_ho", "ar"), ("zh_sft_ho", "zh")] for l in NONLATIN if l != own])
    add(f"Ho{camel(mdl)}TransferVsMatchedStd", f"{dstd.mean():+.1f}", s_,
        f"{mdl}: held-out ar/zh-SFT minus held-out matched English, standard F1, off-diagonal")
    for k, nm in [((mdl, "ar_sft_ho"), "Ar"), ((mdl, "zh_sft_ho"), "Zh"), ((mdl, "en_matched_ho"), "Matched")]:
        add(f"Ho{camel(mdl)}{nm}NonLatinEng", f"{100 * group_mean(k, NONLATIN, 'eng'):.0f}", src(k),
            f"held-out {k[1]}: % English answers on non-Latin haystacks")
if _ho_bounds:
    add("HoAllTransferVsMatchedMin", f"{min(v[0] for v in _ho_bounds.values()):+.1f}", "derived", "smallest held-out residual over families")
    add("HoAllTransferVsMatchedMax", f"{max(v[0] for v in _ho_bounds.values()):+.1f}", "derived", "largest held-out residual over families")
    add("HoPairMin", f"{min(_ho_pairs):+.1f}", "derived", "held-out adapters: smallest (adapter, language) residual vs matched, SA")
    add("HoPairMax", f"{max(_ho_pairs):+.1f}", "derived", "held-out adapters: largest (adapter, language) residual vs matched, SA")
    add("HoAllEqBoundMax", f"{max(v[1] for v in _ho_bounds.values()):.1f}", "derived", "largest held-out TOST margin over families")
    _std = [float(macros[f"Ho{camel(m)}TransferVsMatchedStd"]["value"]) for m in _ho_bounds]
    add("HoAllStdMin", f"{min(_std):+.1f}", "derived", "smallest held-out standard-F1 'transfer' over families")
    add("HoAllStdMax", f"{max(_std):+.1f}", "derived", "largest held-out standard-F1 'transfer' over families")
# needle-absent SA floors on non-Latin haystacks: does training on the English test questions help the
# matched adapter without the needle?
for mdl in ["llama", "gemma", "mistral"]:
    ks = {c: (mdl, f"{c}_absent") for c in ["en_matched", "ar_sft", "zh_sft", "en_sft"]}
    if not all(k in S for k in ks.values()):
        continue
    fl = {c: group_mean(k, NONLATIN, "sa") for c, k in ks.items()}
    for c, nm in [("en_matched", "Matched"), ("ar_sft", "ArSft"), ("zh_sft", "ZhSft"), ("en_sft", "EnSft")]:
        add(f"Floor{camel(mdl)}{nm}", f1(fl[c]), src(ks[c]), f"{mdl} {c}: needle-absent SA F1, non-Latin")
    add(f"Floor{camel(mdl)}MatchedMinusArZh", f"{fl['en_matched'] - (fl['ar_sft'] + fl['zh_sft']) / 2:+.1f}",
        src(*ks.values()), f"{mdl}: matched English floor minus mean ar/zh-SFT floor (non-Latin, SA)")

# --------------------------------------------------------------------------- harness robustness, Gao error analysis, prompt-matched
HR = ROOT / "metrics" / "harness_robustness.json"
if HR.exists():
    hr = json.load(open(HR)); S_ = "metrics/harness_robustness.json"
    add("HrNoiseTauMedian", f"{hr['noise']['tau_median']:.3f}", S_, "median tau, harness ranking vs item-resampled harness ranking")
    add("HrNoiseTauLow", f"{hr['noise']['tau_p2_5']:.2f}", S_, "2.5th percentile of that tau")
    add("HrNoiseMovedMax", f"{hr['noise']['moved_max']}", S_, "most models moving >= MOVE_THRESH places under resampling")
    add("HrTauLo", f"{hr['tau_ci'][0]:.2f}", S_, "tau(harness, fair) bootstrap CI low")
    add("HrTauHi", f"{hr['tau_ci'][1]:.2f}", S_, "tau(harness, fair) bootstrap CI high")
    add("HrTauThree", f"{hr['tau']:.3f}", S_, "tau(harness, fair), three decimals")
    if "first_sentence" in hr:
        add("HrFirstTau", f"{hr['first_sentence']['tau_harness_sa_first']:.3f}", S_, "tau(harness, SA F1 on first-sentence-truncated answers)")
        add("HrFirstMoved", str(hr["first_sentence"]["moved"]), S_, "models moving, SA F1 on first-sentence answers")
    if "preamble" in hr:
        add("HrPreambleMean", f"{hr['preamble']['mean_pct']:.1f}", S_, "mean % answers that are only a preamble line (cut at first newline)")
        add("HrPreambleMax", f"{hr['preamble']['max_pct']:.1f}", S_, "max per-model % preamble-only answers: " + hr["preamble"]["max_model"])
    add("HrTauLoThree", f"{hr['tau_ci'][0]:.3f}", S_, "tau CI low, three decimals")
    add("HrTauHiThree", f"{hr['tau_ci'][1]:.3f}", S_, "tau CI high, three decimals")
    add("HrCleanN", f"{hr['clean']['n_models']}", S_, "models left after dropping degenerate runs")
    add("HrCleanDropped", f"{len(hr['clean']['dropped'])}", S_, "models dropped as degenerate")
    add("HrCleanThresh", f"{hr['clean']['threshold_pct']}", S_, "degenerate threshold, % empty or very long answers")
    add("HrCleanTau", f"{hr['clean']['tau']:.2f}", S_, "tau without degenerate runs")
    add("HrCleanMoved", f"{hr['clean']['moved']}", S_, "models moving without degenerate runs")
    for kind, nm in [("base", "Base"), ("instruct", "Inst")]:
        add(f"Hr{nm}N", f"{hr['by_kind'][kind]['n_models']}", S_, f"{kind} models in the per-model set")
        add(f"Hr{nm}Tau", f"{hr['by_kind'][kind]['tau']:.2f}", S_, f"tau within {kind} models")
    c = hr.get("closed")
    if c and c["n_models"] == hr["n_models"]:
        add("HrCbFairMean", f"{c['cb_fair_mean']:.1f}", S_, "closed-book fair F1, mean over models")
        add("HrCbFairMax", f"{c['cb_fair_max']:.1f}", S_, "closed-book fair F1, max over models")
        add("HrReadGain", f"{c['gain_reading_only_mean']:+.1f}", S_, "mean gain after removing credit on closed-book-answerable items")
        add("HrReadTau", f"{c['tau_reading_only']:.2f}", S_, "tau after removing closed-book-answerable credit")
        add("HrReadMoved", f"{c['moved_reading_only']}", S_, "models moving after removing closed-book-answerable credit")
        add("HrReadAnyGain", f"{c['gain_reading_any_mean']:+.1f}", S_, "mean gain after removing credit wherever closed-book SA > 0")
        add("HrReadAnyTau", f"{c['tau_reading_any']:.2f}", S_, "tau after removing credit wherever closed-book SA > 0")
        add("HrReadAnyMoved", f"{c['moved_reading_any']}", S_, "models moving after removing credit wherever closed-book SA > 0")
GE = ROOT / "metrics" / "gao_error_analysis.json"
if GE.exists():
    ge = json.load(open(GE)); S_ = "metrics/gao_error_analysis.json"
    add("GaoErrN", f"{ge['_summary']['n_models']}", S_, "models in their Table 1 we compare")
    add("GaoErrClosestVtwoN", f"{ge['_summary']['n_closest_v2']}", S_, "models whose published language-error rate is closer to our v2 outputs")
    add("GaoErrFoneVoneN", f"{ge['_summary']['n_f1_v1_err_v2']}", S_, "models whose published F1 matches only v1 outputs but error rate matches v2")
    _g = [abs(v["v1"] - v["published"]) for m, v in ge.items() if m != "_summary" and v["f1_templates"] == ["v1"]]
    add("GaoErrFoneVoneGapMin", f"{min(_g):.0f}", S_, "those models: |published error rate - v1 rate|, min (points)")
    add("GaoErrFoneVoneGapMax", f"{max(_g):.0f}", S_, "those models: |published error rate - v1 rate|, max (points)")
    add("GaoErrFoneVoneGapMedian", f"{float(np.median(_g)):.0f}", S_, "those models: |published error rate - v1 rate|, median (points)")
    for m, nm in [("llama-3.1-base-8b", "BaseEight"), ("llama-3.1-base-70b", "BaseSeventy")]:
        add(f"GaoErr{nm}Pub", f"{ge[m]['published']:.2f}", "Gao et al. 2025 Table 1", f"{m}: published language-error rate")
        add(f"GaoErr{nm}Vone", f"{ge[m]['v1']:.1f}", S_, f"{m}: our language-error rate, v1 outputs")
        add(f"GaoErr{nm}Vtwo", f"{ge[m]['v2']:.1f}", S_, f"{m}: our language-error rate, v2 outputs")
if XMRC.exists() and xs.get("prompt_matched"):
    S_ = "metrics/xmrc_summary.json"
    for m, nm in [("llama-3.1-base-70b", "MpBaseSeventy"), ("qwen-2.5-instruct-72b", "MpQwenInstSeventyTwo")]:
        r = xs["prompt_matched"].get(m)
        if r:
            add(f"Xmrc{nm}F", f"{r['enx_f1']:.1f}", S_, f"{m}, prompt-matched: en-x F1")
            add(f"Xmrc{nm}Sa", f"{r['enx_sa']:.1f}", S_, f"{m}, prompt-matched: en-x SA F1")
            add(f"Xmrc{nm}Native", f"{r['nonlatin_native_output']:.1f}", S_, f"{m}, prompt-matched: % question-language answers")
    tr_ = xs.get("template_rules")
    if tr_:
        add("XmrcRuleScaleSaMin", f"{min(v['scale_sa'] for v in tr_.values()):+.1f}", S_, "matched-prompt scale gain (SA), min over template rules")
        add("XmrcRuleScaleSaMax", f"{max(v['scale_sa'] for v in tr_.values()):+.1f}", S_, "matched-prompt scale gain (SA), max over template rules")
        add("XmrcRulePostSaMin", f"{min(v['post_sa'] for v in tr_.values()):+.1f}", S_, "matched-prompt post-training gain (SA), min over template rules")
        add("XmrcRulePostSaMax", f"{max(v['post_sa'] for v in tr_.values()):+.1f}", S_, "matched-prompt post-training gain (SA), max over template rules")
        _cx = [v["scale_cx"] - v["post_cx"] for v in tr_.values() if "scale_cx" in v]
        if _cx:
            add("XmrcRuleSmpCxMin", f"{min(_cx):+.1f}", S_, "English-instruction prompts: scale minus post under containment, min over template rules")
            add("XmrcRuleSmpCxMax", f"{max(_cx):+.1f}", S_, "English-instruction prompts: scale minus post under containment, max over template rules")
        _sa = [v["scale_sa"] - v["post_sa"] for v in tr_.values()]
        add("XmrcRuleSmpSaMin", f"{min(_sa):+.1f}", S_, "English-instruction prompts: scale minus post under SA F1, min over template rules")
        add("XmrcRuleSmpSaMax", f"{max(_sa):+.1f}", S_, "English-instruction prompts: scale minus post under SA F1, max over template rules")
        trr = xs.get("template_rules_rev")
        if trr:
            _rv = [v[f"scale_{m}"] - v[f"post_{m}"] for v in trr.values() for m in ["f1", "sa", "cx"]]
            add("XmrcRevRuleSmpMin", f"{min(_rv):+.1f}", S_, "no-instruction prompts: scale minus post, min over template rules and scores")
            add("XmrcRevRuleSmpMax", f"{max(_rv):+.1f}", S_, "no-instruction prompts: scale minus post, max over template rules and scores")
        add("XmrcRuleN", str(len(tr_)), S_, "template-choice rules compared")
        add("XmrcMpBaseSeventyVoneNative", f"{tr_['v1']['native_70b']:.1f}", S_,
            "Llama-3.1-70B base, English prompt, template v1 fixed: % question-language answers")
    qf = xs.get("qwen72_format", {})
    if "matched_prompt" in qf:
        add("XmrcQwenSeventyTwoNoAnswerLinePct", f"{qf['their_prompt']['no_answer_line_pct']:.0f}", S_,
            "Qwen-2.5-72B-Instruct, their prompt: % outputs without an 'Answer:' line")
        add("XmrcQwenSeventyTwoChars", f"{qf['their_prompt']['mean_answer_chars']:.0f}", S_, "their prompt: mean answer length (chars)")
        add("XmrcMpQwenSeventyTwoChars", f"{qf['matched_prompt']['mean_answer_chars']:.0f}", S_, "matched prompt: mean answer length (chars)")
    for m, nm in [("llama-3.1-base-8b", "BaseEight"), ("llama-3.1-instruct-70b", "InstSeventy")]:
        add(f"Xmrc{nm}Chars", f"{xs['models'][m]['mean_answer_chars']:.0f}", S_, f"{m}: mean answer length (chars)")
    if "llama-3.1-base-70b" in xs.get("prompt_matched", {}):
        add("XmrcMpBaseSeventyChars", f"{xs['prompt_matched']['llama-3.1-base-70b']['mean_answer_chars']:.0f}", S_,
            "Llama-3.1-70B base, English prompt: mean answer length (chars)")
    _pm = [abs(r["enx_f1_per_model"] - r["enx_published"]) for r in xs["models"].values() if r["enx_published"] is not None]
    add("XmrcPerModelRuleMaxMeanDiff", f"{max(_pm):.1f}", S_, "reproduction: max |ours - published| mean F1 with one template per model")
    add("XmrcPerModelRuleMedianMeanDiff", f"{float(np.median(_pm)):.1f}", S_, "reproduction: median |ours - published| with one template per model")
    rv = xs.get("contrasts", {})
    if "scale_minus_post_70b_rev" in rv:
        # reverse prompt matching: all Llama-3.1 models with the large-model prompt (no English-answer instruction);
        # contrast macros (XmrcRev*) come from the contrasts loop above
        _rv = rv["scale_minus_post_70b_rev"]
        add("XmrcRevScaleMinusPostMin", f"{min(v['diff'] for v in _rv.values()):+.1f}", S_, "reverse-matched: scale minus post, min over rules")
        add("XmrcRevScaleMinusPostMax", f"{max(v['diff'] for v in _rv.values()):+.1f}", S_, "reverse-matched: scale minus post, max over rules")
        for k_, nm_ in [("llama-3.1-base-8b-p70b", "RevBaseEight"), ("llama-3.1-instruct-70b-p70bL", "RevInstSeventy")]:
            r_ = xs["prompt_matched"][k_]
            add(f"Xmrc{nm_}F", f"{r_['enx_f1']:.1f}", S_, f"{k_}: en-x F1")
            add(f"Xmrc{nm_}Native", f"{r_['nonlatin_native_output']:.1f}", S_, f"{k_}: % question-language answers")
            add(f"Xmrc{nm_}Chars", f"{r_['mean_answer_chars']:.0f}", S_, f"{k_}: mean answer length (chars)")
    cc = xs.get("content_caps")
    if cc:
        # length-capped content credit (contains either reference; longer answers get no credit)
        CAPN = {"first": "First", "20": "Twenty", "10": "Ten", "5": "Five"}
        for cap, r in cc.items():
            for k, nm in [("scale", "Scale"), ("post", "Post"), ("scale_minus_post", "ScaleMinusPost")]:
                add(f"XmrcCap{CAPN[cap]}{nm}", f"{r[k]['diff']:+.1f}", S_, f"content credit capped at {cap}: {k} (matched prompts)")
            add(f"XmrcCap{CAPN[cap]}ScaleMinusPostLo", f"{r['scale_minus_post']['lo']:+.1f}", S_, f"cap {cap}: scale minus post, CI low")
            add(f"XmrcCap{CAPN[cap]}ScaleMinusPostHi", f"{r['scale_minus_post']['hi']:+.1f}", S_, f"cap {cap}: scale minus post, CI high")
        smp = [r["scale_minus_post"]["diff"] for r in cc.values()]
        add("XmrcCapScaleMinusPostMin", f"{min(smp):+.1f}", S_, "scale minus post under content credit, min over length caps")
        add("XmrcCapScaleMinusPostMax", f"{max(smp):+.1f}", S_, "scale minus post under content credit, max over length caps")
        add("XmrcCapNExcludingZero", str(sum(r["scale_minus_post"]["lo"] > 0 for r in cc.values())), S_,
            "length caps whose scale-minus-post CI excludes zero")
        add("XmrcCapN", str(len(cc)), S_, "number of length caps")
        caps_w = sorted(int(c) for c in cc if c.isdigit())
        add("XmrcCapWordsMin", str(caps_w[0]), "analysis/xmrc_analysis.py CONTENT_CAPS", "smallest word cap")
        add("XmrcCapWordsMax", str(caps_w[-1]), "analysis/xmrc_analysis.py CONTENT_CAPS", "largest word cap")
        add("XmrcCapWordsMid", str(caps_w[1]), "analysis/xmrc_analysis.py CONTENT_CAPS", "middle word cap")
    q = xs["models"]["qwen-2.5-instruct-72b"]; qb = xs["models"]["qwen-2.5-base-72b"]
    add("XmrcQwenInstSeventyTwoF", f"{q['enx_f1']:.1f}", S_, "Qwen-2.5-72B-Instruct, their prompt: en-x F1")
    add("XmrcQwenBaseSeventyTwoF", f"{qb['enx_f1']:.1f}", S_, "Qwen-2.5-72B base: en-x F1")

# --------------------------------------------------------------------------- distant Latin-script control
# Vietnamese and Turkish (Latin script, unrelated to English; scripts/phaseAG_distant_latin.sh) next to the
# German/Spanish and non-Latin cells of the same systems. EngOnly: answers correct against the English
# reference (F1 >= 50) but not against the native one -- credit that only SA F1 gives.
DL_SYS = {"Base": ("preds_phaseQ_base_standard.json", "preds_phaseAG_base_standard.json", "preds_phaseAG_base_needle_absent.json"),
          "EnSft": ("preds_phaseQ_en_sft_standard.json", "preds_phaseAG_en_sft_standard.json", "preds_phaseAG_en_sft_needle_absent.json"),
          "LlamaInst": ("preds_phaseU_llama_inst_standard.json", "preds_phaseAG_llama_inst_standard.json", "preds_phaseAG_llama_inst_needle_absent.json"),
          "QwenInst": ("preds_phaseU_qwen25_inst_standard.json", "preds_phaseAG_qwen25_inst_standard.json", "preds_phaseAG_qwen25_inst_needle_absent.json")}
if all((M_IN / f).exists() for v in DL_SYS.values() for f in v):
    _xq = {l: load_from_disk(str(ROOT / f"data/xquad/{l}")) for l in ["vi", "tr"]}
    def _gold(l, i):
        return (_xq[l] if l in _xq else XQ[l])[i]["answers"]["text"]
    def _score(fname, langs):
        rows = [r for r in json.load(open(M_IN / fname))["results"] if r["lang"] in langs]
        nat = np.array([max(nat_f1(r["pred"], g, r["lang"]) for g in _gold(r["lang"], r["idx"])) for r in rows])
        en = np.array([max(f1_score(r["pred"], g) for g in XQ["en"][r["idx"]]["answers"]["text"]) for r in rows])
        return {"nat": nat.mean(), "sa": np.maximum(nat, en).mean(), "engonly": 100 * ((en >= THRESH) & (nat < THRESH)).mean()}
    S_ = "metrics/preds_phaseAG_*.json"
    for nm, (ref, std_, absent) in DL_SYS.items():
        for grp, f_, langs in [("NonLatin", ref, NONLATIN), ("DeEs", ref, LATIN), ("ViTr", std_, ["vi", "tr"])]:
            r_ = _score(f_, langs)
            add(f"Dl{nm}{grp}Nat", f1(r_["nat"]), S_, f"{nm}, {grp}: native F1")
            add(f"Dl{nm}{grp}Sa", f1(r_["sa"]), S_, f"{nm}, {grp}: SA F1")
            add(f"Dl{nm}{grp}EngOnly", f"{r_['engonly']:.0f}", S_, f"{nm}, {grp}: % answers correct only against the English reference")
        add(f"Dl{nm}ViTrFloorSa", f1(_score(absent, ["vi", "tr"])["sa"]), S_, f"{nm}: needle-absent SA F1 on vi/tr")

# --------------------------------------------------------------------------- monolingual baseline (mlqa_en_en)
MB = ROOT / "metrics" / "monolingual_baseline.json"
if MB.exists():
    mb = json.load(open(MB)); S_ = "metrics/monolingual_baseline.json"
    add("MonoN", str(mb["n_models"]), S_, "models with English-English MLQA runs")
    add("MonoTau", f"{mb['mono_tau_f1_contains']:.2f}", S_, "mlqa_en_en: tau(span F1, containment)")
    add("MonoMoved", str(mb["mono_moved"]), S_, "mlqa_en_en: models moving 5+ places, span F1 vs containment")
    add("MonoGain", f"{mb['mono_gain']:.1f}", S_, "mlqa_en_en: mean containment minus span F1")

# --------------------------------------------------------------------------- Gao et al. verified with their own code
GC = ROOT / "metrics" / "gao_original_code.json"
if GC.exists():
    gc = json.load(open(GC)); S_ = "metrics/gao_original_code.json"; rr_ = gc["runs"]
    add("GaoCodeRunsN", str(len(rr_)), S_, "runs of their unmodified code (model x template)")
    add("GaoCodeMaxLangDiff", f"{max(r['max_abs_lang_diff'] for r in rr_.values()):.1f}", S_, "max per-language |their F1 - ours| over all runs")
    add("GaoCodeEightVoneF", f"{rr_['llama-3.1-base-8b-v1']['enx_f1_theirs']:.1f}", S_, "their code, Llama-3.1-8B base, v1: en-x F1")
    add("GaoCodeEightVtwoF", f"{rr_['llama-3.1-base-8b-v2']['enx_f1_theirs']:.1f}", S_, "their code, Llama-3.1-8B base, v2: en-x F1")
    add("GaoCodeErrVone", f"{gc['lang_error_8b']['v1']:.1f}", S_, "their language-error script on their v1 outputs, Llama-3.1-8B base")
    add("GaoCodeErrVtwo", f"{gc['lang_error_8b']['v2']:.2f}", S_, "their language-error script on their v2 outputs, Llama-3.1-8B base")
    assert not rr_["llama-3.1-base-70b-v2"]["english_instruction"] and not rr_["qwen-2.5-instruct-72b-v2"]["english_instruction"]
    assert rr_["llama-3.1-instruct-70b-v2"]["english_instruction"] and rr_["llama-3.1-base-8b-v2"]["english_instruction"]

# --------------------------------------------------------------------------- other harness QA tasks (answer form)
BQ = ROOT / "metrics" / "broadqa_summary.json"
if BQ.exists():
    bq = json.load(open(BQ)); S_ = "metrics/broadqa_summary.json"; tk = bq["tasks"]
    TN = {"xquad_en": "XquadEn", "xquad_other": "XquadOther", "drop": "Drop", "coqa": "Coqa", "triviaqa": "Trivia"}
    add("BqN", str(bq["n_models"]), S_, "models in the other-task check")
    sys.path.insert(0, str(ROOT / "analysis"))
    from broadqa_analysis import XQ as _XQ
    add("BqXquadLangN", str(len(_XQ)), "analysis/broadqa_analysis.py XQ", "XQuAD languages in the other-task check")
    add("BqXquadOtherN", str(len(_XQ) - 1), "analysis/broadqa_analysis.py XQ", "XQuAD languages other than English")
    for k, nm in TN.items():
        add(f"Bq{nm}Tau", f"{tk[k]['tau']:.2f}", S_, f"{k}: tau(harness score, containment)")
        add(f"Bq{nm}Moved", str(tk[k]["moved"]), S_, f"{k}: models moving 5+ places")
        add(f"Bq{nm}Gap", f"{tk[k]['mean_gap']:.1f}", S_, f"{k}: mean containment minus harness score")
    add("BqTauMin", f"{min(tk[k]['tau'] for k in TN):.2f}", S_, "min tau over the other tasks")
    add("BqTauMax", f"{max(tk[k]['tau'] for k in TN):.2f}", S_, "max tau over the other tasks")
    add("BqMovedMin", str(min(tk[k]["moved"] for k in TN)), S_, "min models moving over the other tasks")
    add("BqMovedMax", str(max(tk[k]["moved"] for k in TN)), S_, "max models moving over the other tasks")

# --------------------------------------------------------------------------- chance baseline for SA credit
# second reference taken from a different item (analysis/chance_baseline.py): what a second reference buys by chance
CB = ROOT / "metrics" / "chance_baseline.json"
if CB.exists():
    cb = json.load(open(CB)); S_ = "metrics/chance_baseline.json"; h_ = cb["harness"]
    add("ChanceGain", f"{h_['gain_chance']:.1f}", S_, "harness: mean gain from a mismatched parallel reference")
    add("ChanceGainMax", f"{h_['max_gain_chance']:.1f}", S_, "harness: max per-model gain from a mismatched reference")
    add("ChanceTau", f"{h_['tau_chance']:.2f}", S_, "harness: tau(stock, chance-credited)")
    add("ChanceMoved", str(h_["moved_chance"]), S_, "harness: models moving 5+ places under chance credit")
    add("ChanceNiahShareMax", f"{max(v['share_removed_chance'] for v in cb['niah'].values()):.0f}", S_,
        "NIAH Llama base/en-SFT: max % of native gap removed by a mismatched English reference")

# --------------------------------------------------------------------------- larger harness models
# Qwen2.5-32B/72B and Llama-3.1-70B on the same harness tasks (analysis/scale_large_analysis.py); kept out
# of the main 33-model study, whose macros are unchanged.
LG = ROOT / "metrics" / "scale_large_summary.json"
if LG.exists():
    lg = json.load(open(LG)); S_ = "metrics/scale_large_summary.json"; rk = lg["ranking_with_large"]
    add("LgAddedN", str(rk["n_added"]), S_, "larger models added (one run per model)")
    add("LgPoolN", str(rk["n_models"]), S_, "models in the ranking with the larger ones added")
    add("LgTau", f"{rk['kendall_tau']:.2f}", S_, "tau(stock, SA) with larger models added")
    add("LgMoved", str(rk["moving_5plus"]), S_, "models moving 5+ ranks (stock vs SA), larger models added")
    add("LgTauCx", f"{rk['kendall_tau_cx']:.2f}", S_, "tau(stock, contains either) with larger models added")
    add("LgMovedCx", str(rk["moving_5plus_cx"]), S_, "models moving 5+ ranks (stock vs contains), larger models added")
    add("LgMeanGain", f"{lg['large_mean_gain']:.1f}", S_, "mean SA gain of the larger models")
    add("LgMinGain", f"{lg['large_min_gain']:.1f}", S_, "min SA gain of the larger models")
    add("LgMaxGain", f"{lg['large_max_gain']:.1f}", S_, "max SA gain of the larger models")
    R = lg["runs"]; sm_ = lg["same_family_small"]
    for n, nm in [("qwen25_72b_inst_chat", "QwenSevTwoInst"), ("qwen25_32b_inst_chat", "QwenThirtyTwoInst"),
                  ("qwen25_72b", "QwenSevTwoBase"), ("qwen25_32b", "QwenThirtyTwoBase"), ("llama31_70b", "LlamaSeventyBase"), ("llama31_70b_inst_chat", "LlamaSeventyInst")]:
        r = R[n]
        add(f"Lg{nm}F", f"{r['f1']:.1f}", S_, f"{n}: stock F1 (non-Latin forward)")
        add(f"Lg{nm}Sa", f"{r['f1_sa']:.1f}", S_, f"{n}: SA F1")
        add(f"Lg{nm}Gain", f"{r['gain']:.1f}", S_, f"{n}: SA gain")
        add(f"Lg{nm}Cx", f"{r['cx']:.1f}", S_, f"{n}: contains either reference")
        add(f"Lg{nm}Eng", f"{r['english_output']:.0f}", S_, f"{n}: % English answers")
        add(f"Lg{nm}Chars", f"{r['median_chars']:.0f}", S_, f"{n}: median answer length (chars)")
        ordn = lambda k: f"{k}{'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th')}"
        if r["rank_std_of_pool"] is not None:
            add(f"Lg{nm}RankStd", ordn(r["rank_std_of_pool"]), S_, f"{n}: rank (ordinal) under stock F1 among the pooled models")
            add(f"Lg{nm}RankCx", ordn(r["rank_cx_of_pool"]), S_, f"{n}: rank (ordinal) under containment among the pooled models")
        add(f"Lg{nm}ClosedSa", f"{r['closed_book_sa']:.1f}", S_, f"{n}: closed-book SA F1")
    add("LgLlamaEightBaseGain", f"{sm_['llama31_8b']['gain']:.1f}", "metrics/scale_summary.json", "Llama-3.1-8B base: SA gain (main study)")
    add("LgQwenFourteenBaseGain", f"{sm_['qwen25_14b']['gain']:.1f}", "metrics/scale_summary.json", "Qwen2.5-14B base: SA gain (main study)")
    add("LgMaxSizeB", f"{max(r['size_b'] for r in R.values()):.0f}", "scripts/scale_configs_large.tsv", "largest added model (B params)")
    # current models (analysis/current_models.py): ranks are for each run inserted alone into the pool
    cm = json.load(open(ROOT / "metrics" / "current_models_summary.json"))
    C_ = "metrics/current_models_summary.json (analysis/current_models.py)"
    assert cm["pool_n"] == rk["n_models"]
    add("CmPoolPlusOneN", str(cm["pool_n"] + 1), C_, "pool size with one current model inserted")
    add("CmPoolMeanGain", f"{cm['pool_mean_gain']:.1f}", C_, "pool mean SA gain (same scoring)")
    for n, nm in [("qwen3_235b_inst_chat", "QwenThreeChat"), ("qwen3_235b_inst", "QwenThreePlain"),
                  ("llama33_70b_inst_chat", "LlamaThreeThreeChat"), ("llama33_70b_inst", "LlamaThreeThreePlain")]:
        r = cm["runs"][n]
        add(f"Cm{nm}F", f"{r['f1']:.1f}", C_, f"{n}: span F1"); add(f"Cm{nm}Sa", f"{r['f1_sa']:.1f}", C_, f"{n}: SA F1")
        add(f"Cm{nm}Gain", f"+{r['gain']:.1f}", C_, f"{n}: SA gain"); add(f"Cm{nm}Cx", f"{r['cx']:.1f}", C_, f"{n}: content credit")
        add(f"Cm{nm}Eng", f"{r['english_output']:.0f}", C_, f"{n}: % English answers")
        for k, kn in [("std", "Std"), ("sa", "Sa"), ("cx", "Cx")]:
            add(f"Cm{nm}Rank{kn}", ordn(r[f"rank_{k}_in_pool"]), C_, f"{n}: rank under {k} if inserted into the pool")

# --------------------------------------------------------------------------- design constants (read from the code that uses them)
def _const(path, name):
    m = re.search(rf"^{name}\s*=\s*([0-9]+)", (ROOT / path).read_text(), re.M)
    assert m, f"{name} not found in {path}"
    return m.group(1)
add("PromptHeadroom", _const("scripts/evaluate.py", "PROMPT_HEADROOM"), "scripts/evaluate.py", "extra tokens for prompt, question and answer beyond the haystack budget")
add("JudgePerCell", _const("analysis/judge_answers.py", "PER_CELL"), "analysis/judge_answers.py", "judged predictions per system and language")
add("NBoot", _const("analysis/generate_macros_v2.py", "N_BOOT"), "analysis/generate_macros_v2.py", "bootstrap replicates")
add("ArShuffles", _const("analysis/generate_macros_v2.py", "AR_SHUFFLES"), "analysis/generate_macros_v2.py", "approximate-randomization shuffles")

# --------------------------------------------------------------------------- content credit (containment) and round-4 judge
if HR.exists() and "containment" in hr:
    c_ = hr["containment"]; S_ = "metrics/harness_robustness.json"
    add("HcTauHarnessCx", f"{c_['tau_harness_cx']:.2f}", S_, "tau, harness F1 vs containment of either reference")
    add("HcMovedHarnessCx", f"{c_['moved_harness_cx']}", S_, "models moving, harness F1 vs containment (either)")
    add("HcTauHarnessCn", f"{c_['tau_harness_cn']:.2f}", S_, "tau, harness F1 vs containment of the passage-language reference")
    add("HcMovedHarnessCn", f"{c_['moved_harness_cn']}", S_, "models moving, harness F1 vs containment (passage language)")
    add("HcTauCnCx", f"{c_['tau_cn_cx']:.2f}", S_, "tau, containment passage-language vs either (answer language alone)")
    add("HcMovedCnCx", f"{c_['moved_cn_cx']}", S_, "models moving, answer language alone under containment")
    add("HcGainCnCx", f"{c_['gain_cn_cx']:+.1f}", S_, "mean gain in containment accuracy from crediting the question-language reference")
    if "gain_harness_cx" in c_:
        add("HcGainHarnessCx", f"{c_['gain_harness_cx']:+.1f}", S_, "mean gain, containment (either reference) minus harness F1")
        add("HcGainTenHarnessCx", str(c_["n_gain10_cx"]), S_, "models gaining 10+ under containment")
        add("HcTopFiveKeptCx", str(c_["top5_kept_cx"]), S_, "harness top-5 models still in the containment top 5")
JR = ROOT / "metrics" / "judge_r4_summary.json"
if JR.exists():
    jr = json.load(open(JR)); S_ = "metrics/judge_r4_summary.json"
    add("JrXmrcItems", f"{jr['xmrc']['n_items']}", S_, "judged items per model, reproduced study")
    add("JrHarnessItems", f"{jr['harness']['n_items_per_model']}", S_, "judged harness items per model")
    add("JrTauHarnessJudge", f"{jr['harness']['tau_harness_judge']:.2f}", S_, "tau, harness F1 vs judge accuracy")
    add("JrTauSaJudge", f"{jr['harness']['tau_sa_judge']:.2f}", S_, "tau, SA F1 vs judge accuracy")
    add("JrSaMissEng", f"{jr['harness']['agreement_english']['sa_miss']:.0f}", S_,
        "harness: % of judge-accepted English answers with SA F1 < 0.5")
    add("JrSaMissOther", f"{jr['harness']['agreement_other']['sa_miss']:.0f}", S_,
        "harness: % of judge-accepted non-English answers with SA F1 < 0.5")
    for k, nm in [("post_70b_matched", "PostSeventy"), ("scale_base_matched", "ScaleBase"), ("scale_minus_post_matched", "ScaleMinusPost")]:
        v = jr["xmrc"][k]
        add(f"Jr{nm}", f"{v['diff']:+.1f}", S_, f"judge: {k}")
        add(f"Jr{nm}Lo", f"{v['lo']:+.1f}", S_, f"judge: {k} CI low")
        add(f"Jr{nm}Hi", f"{v['hi']:+.1f}", S_, f"judge: {k} CI high")

# --------------------------------------------------------------------------- contamination-free needles (phaseAF)
# Invented facts with non-numeric answers (data/synthetic_needles.json): a correct answer, in any language,
# can only come from reading the needle. Scored exactly as the XQuAD needles.
SYN_NAME_TYPES = {"founder", "birthplace"}
SYN = {k: ROOT / "metrics" / f"preds_synth_{k}.json" for k in
       ["llama_base", "llama_en_sft", "llama_inst", "qwen25_inst", "llama_base_absent", "llama_en_sft_absent"]}
if all(f.exists() for f in SYN.values()):
    syn_facts = json.load(open(ROOT / "data" / "synthetic_needles.json"))
    add("SynFactsN", f"{len(syn_facts)}", "data/synthetic_needles.json", "invented facts kept after checks")
    add("SynFactsNameN", str(sum(f["type"] in SYN_NAME_TYPES for f in syn_facts)), "data/synthetic_needles.json", "invented facts with name answers")
    add("SynFactsNounN", str(sum(f["type"] not in SYN_NAME_TYPES for f in syn_facts)), "data/synthetic_needles.json", "invented facts with common-noun answers")
    add("SynFactsCandN", str(json.load(open(ROOT / "data" / "synthetic_needles_log.json"))["n_facts"]), "data/synthetic_needles_log.json", "candidate invented facts generated")
    def syn_score(path):
        rows = json.load(open(path))["results"]
        out = {}
        for l in LANGS:
            rs = [r for r in rows if r["lang"] == l]
            std = np.array([f1_score(r["pred"], r["answer"]) for r in rs])
            nat = np.array([nat_f1(r["pred"], r["answer"], l) for r in rs])
            en = np.array([f1_score(r["pred"], r["answer_en"]) for r in rs])
            out[l] = {"std": std, "nat": nat, "sa": np.maximum(nat, en), "en": en,
                      "eng": np.array([is_english(r["pred"]) for r in rs], float),
                      # name answers (invented names: an English answer needs back-transliteration)
                      # vs. common-noun answers (an English answer is a translation)
                      "name": np.array([r["type"] in SYN_NAME_TYPES for r in rs])}
        return out
    SY = {k: syn_score(f) for k, f in SYN.items()}
    sm = lambda k, ls, m: float(np.mean([SY[k][l][m].mean() for l in ls]))
    for k, nm in [("llama_base", "LlamaBase"), ("llama_en_sft", "LlamaEnSft"), ("llama_inst", "LlamaInst"),
                  ("qwen25_inst", "QwenInst")]:
        gn = sm(k, LATIN, "nat") - sm(k, NONLATIN, "nat"); ga = sm(k, LATIN, "sa") - sm(k, NONLATIN, "sa")
        add(f"Syn{nm}GapStd", f1(sm(k, LATIN, "std") - sm(k, NONLATIN, "std")), str(SYN[k].name), f"synthetic {k}: standard gap")
        add(f"Syn{nm}GapNat", f1(gn), str(SYN[k].name), f"synthetic {k}: native gap")
        add(f"Syn{nm}GapSa", f1(ga), str(SYN[k].name), f"synthetic {k}: SA gap")
        add(f"Syn{nm}GapClosedEngPct", f"{100 * (1 - ga / gn):.0f}" if gn > THRESH / 10 else "--", str(SYN[k].name),
            f"synthetic {k}: % of native gap removed by English credit")
        add(f"Syn{nm}NonLatinSa", f1(sm(k, NONLATIN, "sa")), str(SYN[k].name), f"synthetic {k}: non-Latin SA F1")
        add(f"Syn{nm}NonLatinNat", f1(sm(k, NONLATIN, "nat")), str(SYN[k].name), f"synthetic {k}: non-Latin native F1")
        add(f"Syn{nm}NonLatinEng", f"{100 * sm(k, NONLATIN, 'eng'):.0f}", str(SYN[k].name), f"synthetic {k}: % English answers, non-Latin")
        # correct English answers among standard-F1 failures on non-Latin needles
        fail = np.concatenate([SY[k][l]["std"] == 0 for l in NONLATIN])
        ce = np.concatenate([(SY[k][l]["eng"] == 1) & (SY[k][l]["en"] >= THRESH) for l in NONLATIN])
        add(f"Syn{nm}FailCorrectEnglishPct", f"{100 * (fail & ce).sum() / fail.sum():.0f}", str(SYN[k].name),
            f"synthetic {k}: % of zero-F1 non-Latin answers that are correct English answers")
        # by answer type, non-Latin needles: correct English answers and correct native answers
        for typ, tn in [(True, "Name"), (False, "Noun")]:
            sel = {l: SY[k][l]["name"] == typ for l in NONLATIN}
            n_t = sum(sel[l].sum() for l in NONLATIN)
            ce_t = sum(((SY[k][l]["eng"] == 1) & (SY[k][l]["en"] >= THRESH) & sel[l]).sum() for l in NONLATIN)
            cn_t = sum(((SY[k][l]["nat"] >= THRESH) & sel[l]).sum() for l in NONLATIN)
            add(f"Syn{nm}{tn}CorrectEngPct", f"{100 * ce_t / n_t:.0f}", str(SYN[k].name),
                f"synthetic {k}: % of non-Latin {tn.lower()}-answer items answered correctly in English")
            add(f"Syn{nm}{tn}CorrectNatPct", f"{100 * cn_t / n_t:.0f}", str(SYN[k].name),
                f"synthetic {k}: % of non-Latin {tn.lower()}-answer items answered correctly in the needle's language")
        smt = lambda ls, m, typ: float(np.mean([SY[k][l][m][SY[k][l]["name"] == typ].mean() for l in ls]))
        gn_n = smt(LATIN, "nat", False) - smt(NONLATIN, "nat", False); ga_n = smt(LATIN, "sa", False) - smt(NONLATIN, "sa", False)
        add(f"Syn{nm}NounGapClosedEngPct", f"{100 * (1 - ga_n / gn_n):.0f}" if gn_n > THRESH / 10 else "--", str(SYN[k].name),
            f"synthetic {k}: % of native gap removed by English credit, common-noun answers only")
    # per-template checks: needle-absent floor (containment of either answer, any language) and, for en-SFT,
    # correct-English rate on non-Latin needles per common-noun template
    sys.path.insert(0, str(ROOT / "analysis"))
    from xmrc_analysis import contains as _contains
    _rows = {k: json.load(open(SYN[k]))["results"] for k in SYN}
    _tpl = sorted({f["type"] for f in syn_facts})
    _floor = [100 * np.mean([_contains(r["pred"], [r["answer"], r["answer_en"]]) for r in _rows[k] if r["type"] == t])
              for k in ["llama_base_absent", "llama_en_sft_absent"] for t in _tpl]
    add("SynAbsentTplContainsMax", f"{max(_floor):.0f}", "metrics/preds_synth_*_absent.json",
        "needle-absent: max over systems and templates of % answers containing either answer")
    _ce = []
    for t in _tpl:
        if t in SYN_NAME_TYPES:
            continue
        rs = [r for r in _rows["llama_en_sft"] if r["type"] == t and r["lang"] in NONLATIN]
        _ce.append(100 * np.mean([is_english(r["pred"]) and f1_score(r["pred"], r["answer_en"]) >= THRESH for r in rs]))
    add("SynLlamaEnSftNounTplCorrectEngMin", f"{min(_ce):.0f}", "metrics/preds_synth_llama_en_sft.json", "en-SFT: min over noun templates of % correct English (non-Latin)")
    add("SynLlamaEnSftNounTplCorrectEngMax", f"{max(_ce):.0f}", "metrics/preds_synth_llama_en_sft.json", "en-SFT: max over noun templates of % correct English (non-Latin)")
    for k, nm in [("llama_base_absent", "LlamaBase"), ("llama_en_sft_absent", "LlamaEnSft")]:
        add(f"Syn{nm}FloorSa", f1(sm(k, NONLATIN, "sa")), str(SYN[k].name), f"synthetic {k}: needle-absent SA F1, non-Latin")

# --------------------------------------------------------------------------- write
OUT.mkdir(exist_ok=True)
(OUT / "macros_v2.json").write_text(json.dumps(macros, indent=2, ensure_ascii=False))
with open(OUT / "macros_v2.tex", "w") as f:
    f.write("% AUTO-GENERATED by analysis/generate_macros_v2.py — do not edit\n")
    for name, m in macros.items():
        f.write(f"\\newcommand{{\\{name}}}{{{m['value']}}}\n")
print(f"Wrote {len(macros)} macros -> {OUT}/macros_v2.json, {OUT}/macros_v2.tex" + ("  [PARTIAL: dev only]" if PARTIAL else ""))
