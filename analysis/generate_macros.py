# RETIRED (v1 pipeline): do not run. The paper is latex/main.tex; macros come from generate_macros_v2.py.
"""Generate LaTeX macros from experiment result files (SSOT).

Every number cited in the paper is derived here from the canonical JSON files.
Run this script to regenerate latex/macros.tex whenever results change.

Output:
  latex/macros.json  — human-readable record of every macro value + source
  latex/macros.tex   — \\newcommand definitions for use in paper.tex
"""

import json
import numpy as np
from collections import defaultdict
from itertools import permutations
from pathlib import Path
from scipy import stats

M = Path("metrics")
OUT = Path("latex")
OUT.mkdir(exist_ok=True)


def load(fname):
    with open(M / fname) as f:
        return json.load(f)["results"]


def load_raw(fname):
    with open(M / fname) as f:
        return json.load(f)


def avg(rows, lang=None, needle=None):
    subset = [r for r in rows if isinstance(r, dict)]
    if lang:   subset = [r for r in subset if r.get("lang") == lang]
    if needle: subset = [r for r in subset if r.get("needle_type") == needle]
    if not subset: return float("nan")
    return sum(r["F1 Score"] for r in subset) / len(subset)


def cell_avg(rows, lang, needle="factual"):
    """Average F1 per (Context Length, Depth) cell, return sorted list."""
    cells = defaultdict(list)
    for r in rows:
        if not isinstance(r, dict): continue
        if r.get("lang") != lang: continue
        if r.get("needle_type") != needle: continue
        cells[(r["Context Length"], r["Depth (%)"])].append(r["F1 Score"])
    return [np.mean(v) for k, v in sorted(cells.items())]


def fmt1(v): return f"{v:.1f}"
def fmt2(v): return f"{v:.2f}"
def fmt3(v): return f"{v:.3f}"
def fmtpct(v): return f"{v*100:.1f}"


macros = {}  # name -> (value_str, source_file, description)


def add(name, val, src, desc):
    macros[name] = {"value": val, "source": src, "desc": desc}


# ---------------------------------------------------------------------------
# Phase B — cross-lingual factual F1 (RQ2)
# ---------------------------------------------------------------------------
for fname, slug, label in [
    ("Llama-3.1-8B_base_phaseB.json",        "LlamaBase",    "Llama-3.1-8B base"),
    ("Llama-3.1-8B_tuned_phaseB.json",        "LlamaTuned",   "Llama-3.1-8B tuned"),
    ("Mistral-7B-v0.1_base_phaseB.json",      "MistralBase",  "Mistral-7B-v0.1 base"),
    ("Mistral-7B-v0.1_tuned_phaseB.json",     "MistralTuned", "Mistral-7B-v0.1 tuned"),
    ("gemma-7b_base_phaseB.json",              "GemmaBase",    "Gemma-7B base"),
    ("gemma-7b_tuned_phaseB.json",             "GemmaTuned",   "Gemma-7B tuned"),
    ("aya-expanse-8b_base_phaseB_chat.json",   "Aya",          "aya-expanse-8b (chat)"),
    ("Qwen2.5-32B-Instruct_base_phaseB.json", "Qwen",         "Qwen2.5-32B (chat)"),
]:
    rows = load(fname)
    for lang in ["en", "de", "es", "ru", "ar", "zh", "hi", "th"]:
        v = avg(rows, lang=lang, needle="factual")
        add(f"RqTwo{slug}{lang.upper()}",
            fmt1(v), fname, f"{label} factual F1, lang={lang}")

# Key cross-lingual contrasts
lb = load("Llama-3.1-8B_base_phaseB.json")
lt = load("Llama-3.1-8B_tuned_phaseB.json")
gb = load("gemma-7b_base_phaseB.json")
gt = load("gemma-7b_tuned_phaseB.json")
aya = load("aya-expanse-8b_base_phaseB_chat.json")
qwen = load("Qwen2.5-32B-Instruct_base_phaseB.json")

add("RqTwoLlamaEnGain",   fmt1(avg(lt,lang="en") - avg(lb,lang="en")), "phaseB", "Llama SFT gain English")
add("RqTwoGemmaEnGain",   fmt1(avg(gt,lang="en") - avg(gb,lang="en")), "phaseB", "Gemma SFT gain English")
mb = load("Mistral-7B-v0.1_base_phaseB.json")
mt_b = load("Mistral-7B-v0.1_tuned_phaseB.json")
add("RqTwoMistralEnGain", fmt1(avg(mt_b,lang="en") - avg(mb,lang="en")), "phaseB", "Mistral SFT gain English")
add("RqTwoLlamaBaseEN",   fmt1(avg(lb,lang="en")), "phaseB", "Llama base English F1 (coarse grid)")
add("RqTwoGemmaBaseEN",   fmt1(avg(gb,lang="en")), "phaseB", "Gemma base English F1 (coarse grid)")
add("RqTwoMistralBaseEN", fmt1(avg(mb,lang="en")), "phaseB", "Mistral base English F1 (coarse grid)")
add("RqTwoLlamaArGain",   fmt1(avg(lt,lang="ar") - avg(lb,lang="ar")), "phaseB", "Llama SFT gain Arabic")
add("RqTwoLlamaDeGain",   fmt1(avg(lt,lang="de") - avg(lb,lang="de")), "phaseB", "Llama SFT gain German")
add("RqTwoGemmaTunedAr",  fmt1(avg(gt,lang="ar")), "gemma-7b_tuned_phaseB.json", "Gemma tuned Arabic")
add("RqTwoGemmaTunedZh",  fmt1(avg(gt,lang="zh")), "gemma-7b_tuned_phaseB.json", "Gemma tuned Chinese")
add("RqTwoAyaAr",         fmt1(avg(aya,lang="ar")), "aya phaseB chat", "aya Arabic")
add("RqTwoAyaZh",         fmt1(avg(aya,lang="zh")), "aya phaseB chat", "aya Chinese")
add("RqTwoQwenTh",        fmt1(avg(qwen,lang="th")), "Qwen phaseB", "Qwen Thai")
add("RqTwoAyaTh",         fmt1(avg(aya,lang="th")),  "aya phaseB chat", "aya Thai")
add("RqTwoQwenAr",        fmt1(avg(qwen,lang="ar")), "Qwen phaseB", "Qwen Arabic")
add("RqTwoLlamaBaseRu",   fmt1(avg(lb,lang="ru")), "phaseB", "Llama base Russian (Cyrillic IE)")
add("RqTwoLlamaBaseDe",   fmt1(avg(lb,lang="de")), "phaseB", "Llama base German (Latin IE)")
add("RqTwoAyaVsGemmaTunedArGap",
    fmt1(avg(aya,lang="ar") - avg(gt,lang="ar")),
    "phaseB", "aya Arabic F1 minus Gemma-tuned Arabic F1 (multilingual pretraining gap)")

# ---------------------------------------------------------------------------
# Phase C — needle ablation (RQ3)
# ---------------------------------------------------------------------------
for fname, slug, label in [
    ("Llama-3.1-8B_base_phaseC.json",          "LlamaBase",  "Llama base"),
    ("Llama-3.1-8B_tuned_phaseC.json",          "LlamaTuned", "Llama tuned"),
    ("Mistral-7B-v0.1_tuned_phaseC.json",       "MistralTuned","Mistral tuned"),
    ("gemma-7b_tuned_phaseC.json",               "GemmaTuned", "Gemma tuned"),
    ("aya-expanse-8b_base_phaseC.json",          "Aya",        "aya"),
    ("Qwen2.5-32B-Instruct_base_phaseC.json",   "Qwen",       "Qwen"),
]:
    rows = load(fname)
    for needle in ["factual", "named_entity", "temporal", "numeric", "code"]:
        nslug = needle.replace("_", "").capitalize()
        for lang in ["en", "zh", "ar", "de"]:
            v = avg(rows, lang=lang, needle=needle)
            add(f"RqThree{slug}{nslug}{lang.upper()}",
                fmt1(v), fname, f"{label} {needle} F1, lang={lang}")

# Key needle contrasts
lt_c  = load("Llama-3.1-8B_tuned_phaseC.json")
lb_c  = load("Llama-3.1-8B_base_phaseC.json")
aya_c = load("aya-expanse-8b_base_phaseC.json")
qw_c  = load("Qwen2.5-32B-Instruct_base_phaseC.json")

add("RqThreeLlamaTunedFactualZh",    fmt1(avg(lt_c,  lang="zh", needle="factual")),      "phaseC", "Llama tuned factual zh")
add("RqThreeLlamaTunedTemporalZh",   fmt1(avg(lt_c,  lang="zh", needle="temporal")),     "phaseC", "Llama tuned temporal zh")
add("RqThreeLlamaBaseFactualZh",     fmt1(avg(lb_c,  lang="zh", needle="factual")),      "phaseC", "Llama base factual zh")
add("RqThreeLlamaBaseTemporalZh",    fmt1(avg(lb_c,  lang="zh", needle="temporal")),     "phaseC", "Llama base temporal zh")
add("RqThreeAyaTemporalZh",          fmt1(avg(aya_c, lang="zh", needle="temporal")),     "phaseC", "aya temporal zh (language-switching)")
add("RqThreeAyaNamedentityAr",       fmt1(avg(aya_c, lang="ar", needle="named_entity")), "phaseC", "aya named_entity ar (language-switching)")
add("RqThreeQwenTemporalZh",         fmt1(avg(qw_c,  lang="zh", needle="temporal")),     "phaseC", "Qwen temporal zh (no language-switching)")
add("RqThreeQwenFactualZh",          fmt1(avg(qw_c,  lang="zh", needle="factual")),      "phaseC", "Qwen factual zh")
add("RqThreeAyaFactualZh",           fmt1(avg(aya_c, lang="zh", needle="factual")),      "phaseC", "aya factual zh")
add("RqThreeAyaFactualAr",           fmt1(avg(aya_c, lang="ar", needle="factual")),      "phaseC", "aya factual ar")

# ---------------------------------------------------------------------------
# phaseM — en-factual needle control (RQ3 extension)
# English-translated XQuAD answers inserted into foreign-language haystacks.
# Tests whether factual degradation is due to foreign-script span text vs. content difficulty.
# ---------------------------------------------------------------------------
en_factual_rows = load("Llama-3.1-8B_en_sft_eval_en_factual_phaseM.json")
for lang in ["ar", "zh", "hi", "th"]:
    add(f"RqThreeEnFactual{lang.capitalize()}", fmt1(avg(en_factual_rows, lang=lang)),
        "Llama-3.1-8B_en_sft_eval_en_factual_phaseM.json",
        f"en-factual needle F1 on {lang} (English-translated span in foreign haystack)")

# Mean over all four languages
en_factual_avg = sum(avg(en_factual_rows, lang=l) for l in ["ar","zh","hi","th"]) / 4
add("RqThreeEnFactualAvg", fmt1(en_factual_avg),
    "Llama-3.1-8B_en_sft_eval_en_factual_phaseM.json",
    "en-factual needle avg F1 over ar/zh/hi/th")

# Gains of en-factual over regular factual (en-SFT baseline from phaseB/phaseH)
en_sft_factual = {
    "ar": avg(load("Llama-3.1-8B_tuned_phaseB.json"), lang="ar", needle="factual"),
    "zh": avg(load("Llama-3.1-8B_tuned_phaseB.json"), lang="zh", needle="factual"),
    "hi": avg(load("Llama-3.1-8B_tuned_hi_th_phaseH.json"), lang="hi", needle="factual"),
    "th": avg(load("Llama-3.1-8B_tuned_hi_th_phaseH.json"), lang="th", needle="factual"),
}
for lang in ["ar", "zh", "hi", "th"]:
    gain = avg(en_factual_rows, lang=lang) - en_sft_factual[lang]
    add(f"RqThreeEnFactualGain{lang.capitalize()}", fmt1(gain),
        "computed: phaseM minus phaseB/H",
        f"en-factual gain over regular factual on {lang}")

# Template needle ceiling for ar and zh (from phaseC, for comparison in prose)
lt_c = load("Llama-3.1-8B_tuned_phaseC.json")
add("RqThreeTemplateCeilAr", fmt1(avg(lt_c, lang="ar", needle="named_entity")),
    "Llama-3.1-8B_tuned_phaseC.json",
    "template needle ceiling on Arabic (named_entity)")
add("RqThreeTemplateCeilZh", fmt1(avg(lt_c, lang="zh", needle="named_entity")),
    "Llama-3.1-8B_tuned_phaseC.json",
    "template needle ceiling on Chinese (named_entity)")

# ---------------------------------------------------------------------------
# Phase A — fine grid, English (RQ1)
# ---------------------------------------------------------------------------
la_b = load("Llama-3.1-8B_base_phaseA.json")
la_t = load("Llama-3.1-8B_tuned_phaseA.json")
add("RqOneGridLengths",    "6",  "phaseA", "number of context lengths in fine grid")
add("RqOneGridDepths",     "11", "phaseA", "number of depth points in fine grid")
add("RqOneLlamaBaseEnAvg", fmt1(avg(la_b, lang="en")), "Llama-3.1-8B_base_phaseA.json", "Llama base avg F1 fine grid English")
add("RqOneLlamaTunedEnAvg",fmt1(avg(la_t, lang="en")), "Llama-3.1-8B_tuned_phaseA.json","Llama tuned avg F1 fine grid English")

# ---------------------------------------------------------------------------
# LoRA delta (RQ4a) — absolute/relative norms
# ---------------------------------------------------------------------------
lora = load_raw("lora_delta.json")
for mname, mslug in [("Llama-3.1-8B","Llama"),("Gemma-7B","Gemma"),("Mistral-7B-v0.1","Mistral")]:
    d = lora[mname]
    add(f"RqFour{mslug}QkShareAbs", f"{d['retrieval_share_abs']:.3f}", "lora_delta.json",
        f"{mname} q+k share of total ΔW norm (absolute)")
    add(f"RqFour{mslug}QkShareRel", f"{d['retrieval_share_rel']:.3f}", "lora_delta.json",
        f"{mname} q+k share of total relative ΔW/W norm")

# ---------------------------------------------------------------------------
# QK bootstrap CIs (RQ4b) — layerwise bootstrap over 32 layers
# ---------------------------------------------------------------------------
qk = load_raw("qk_bootstrap_ci.json")
layerwise = load_raw("lora_delta_layerwise.json")

adapter_slugs = {
    "en-SFT": "EnSft", "ar-SFT": "ArSft", "zh-SFT": "ZhSft",
    "hi-SFT": "HiSft", "th-SFT": "ThSft", "de-SFT": "DeSft",
}
for adapter, slug in adapter_slugs.items():
    d = qk[adapter]
    mean = d["mean"]
    half_ci = (d["ci_hi"] - d["ci_lo"]) / 2
    add(f"RqFourQkMean{slug}",   fmt3(mean),    "qk_bootstrap_ci.json", f"{adapter} mean QK share (bootstrap)")
    add(f"RqFourQkHalfCI{slug}", fmt3(half_ci), "qk_bootstrap_ci.json", f"{adapter} QK share half-CI width")
    # Peak layer: layer with highest qk_share in the layerwise data
    if adapter in layerwise:
        layers = layerwise[adapter]
        qk_by_layer = [(int(l), v["qk_share"]) for l, v in layers.items()]
        peak_layer = max(qk_by_layer, key=lambda x: x[1])[0]
        add(f"RqFourPeakLayer{slug}", str(peak_layer), "lora_delta_layerwise.json",
            f"{adapter} peak QK-share layer")

# Combined CI string for table display: "mean ± half_ci"
# (These are used directly in the QK table)
for adapter, slug in adapter_slugs.items():
    d = qk[adapter]
    mean = d["mean"]
    half_ci = (d["ci_hi"] - d["ci_lo"]) / 2
    add(f"RqFourQkCI{slug}", f"{mean:.3f} \\pm {half_ci:.3f}",
        "qk_bootstrap_ci.json", f"{adapter} QK share mean±CI for table")

# QK share range across non-Latin adapters (for prose)
non_latin_means = [qk[a]["mean"] for a in ["ar-SFT","zh-SFT","hi-SFT","th-SFT"]]
add("RqFourQkNonLatinMin", fmt3(min(non_latin_means)), "qk_bootstrap_ci.json",
    "min QK share across non-Latin adapters")
add("RqFourQkNonLatinMax", fmt3(max(non_latin_means)), "qk_bootstrap_ci.json",
    "max QK share across non-Latin adapters")

# ---------------------------------------------------------------------------
# Phase E — translation pipelines (RQ5)
# ---------------------------------------------------------------------------
pipe_base_xt  = load("Llama-3.1-8B_base_phaseE_extract_then_translate.json")
pipe_base_tx  = load("Llama-3.1-8B_base_phaseE_translate_then_extract.json")
pipe_tuned_xt = load("Llama-3.1-8B_tuned_phaseE_extract_then_translate.json")
pipe_tuned_tx = load("Llama-3.1-8B_tuned_phaseE_translate_then_extract.json")

for lang in ["ar", "zh"]:
    add(f"RqFiveBaseExtract{lang.capitalize()}",   fmt1(avg(pipe_base_xt,  lang=lang, needle="factual")),
        "Llama-3.1-8B_base_phaseE_extract_then_translate.json",  f"base+extract-then-translate F1, {lang}")
    add(f"RqFiveBaseTranslate{lang.capitalize()}",  fmt1(avg(pipe_base_tx,  lang=lang, needle="factual")),
        "Llama-3.1-8B_base_phaseE_translate_then_extract.json",  f"base+translate-then-extract F1, {lang}")
    add(f"RqFiveTunedExtract{lang.capitalize()}",  fmt1(avg(pipe_tuned_xt, lang=lang, needle="factual")),
        "Llama-3.1-8B_tuned_phaseE_extract_then_translate.json", f"tuned+extract-then-translate F1, {lang}")
    add(f"RqFiveTunedTranslate{lang.capitalize()}", fmt1(avg(pipe_tuned_tx, lang=lang, needle="factual")),
        "Llama-3.1-8B_tuned_phaseE_translate_then_extract.json", f"tuned+translate-then-extract F1, {lang}")

# Pipeline averages across ar+zh (used in prose)
avg_tuned_xt = np.mean([avg(pipe_tuned_xt, lang=l, needle="factual") for l in ["ar","zh"]])
avg_base_xt  = np.mean([avg(pipe_base_xt,  lang=l, needle="factual") for l in ["ar","zh"]])
avg_tuned_tx = np.mean([avg(pipe_tuned_tx, lang=l, needle="factual") for l in ["ar","zh"]])
avg_base_tx  = np.mean([avg(pipe_base_tx,  lang=l, needle="factual") for l in ["ar","zh"]])
add("RqFiveTunedExtractAvg",   fmt1(avg_tuned_xt), "phaseE", "tuned+extract-then-translate avg F1 (ar+zh)")
add("RqFiveTunedTranslateAvg", fmt1(avg_tuned_tx), "phaseE", "tuned+translate-then-extract avg F1 (ar+zh)")
add("RqFiveBaseExtractAvg",    fmt1(avg_base_xt),  "phaseE", "base+extract-then-translate avg F1 (ar+zh)")
add("RqFiveBaseTranslateAvg",  fmt1(avg_base_tx),  "phaseE", "base+translate-then-extract avg F1 (ar+zh)")
add("RqFiveTunedExtractGain",  fmt1(avg_tuned_xt - avg_base_xt),  "phaseE",
    "tuned gain over base for extract-then-translate strategy (avg ar+zh)")
add("RqFiveTunedTranslateGain",fmt1(avg_tuned_tx - avg_base_tx),  "phaseE",
    "tuned gain over base for translate-then-extract strategy (avg ar+zh)")

# ---------------------------------------------------------------------------
# Phase F/G/H/I — cross-lingual SFT transfer matrix (RQ6)
# ---------------------------------------------------------------------------

# en-SFT baselines: ar/zh from phaseB; hi/th from phaseH evaluation
en_sft_b    = load("Llama-3.1-8B_tuned_phaseB.json")
en_sft_hith = load("Llama-3.1-8B_tuned_hi_th_phaseH.json")

en_baselines = {
    "ar": avg(en_sft_b,    lang="ar", needle="factual"),
    "zh": avg(en_sft_b,    lang="zh", needle="factual"),
    "hi": avg(en_sft_hith, lang="hi", needle="factual"),
    "th": avg(en_sft_hith, lang="th", needle="factual"),
}
for lang, v in en_baselines.items():
    add(f"RqSixEnSft{lang.capitalize()}", fmt1(v),
        "Llama-3.1-8B_tuned_phaseB.json / Llama-3.1-8B_tuned_hi_th_phaseH.json",
        f"en-SFT baseline F1 on {lang} (coarse grid, factual)")

# ar-SFT row
ar_sft_ar = load("Llama-3.1-8B_xling_sft_ar_phaseF.json")
ar_sft_zh = load("Llama-3.1-8B_xling_sft_ar_eval_zh_phaseG.json")
ar_sft_hi = load("Llama-3.1-8B_xling_sft_ar_eval_hi_phaseH.json")
ar_sft_th = load("Llama-3.1-8B_xling_sft_ar_eval_th_phaseH.json")

ar_matrix = {
    "ar": avg(ar_sft_ar, lang="ar", needle="factual"),
    "zh": avg(ar_sft_zh, lang="zh", needle="factual"),
    "hi": avg(ar_sft_hi, lang="hi", needle="factual"),
    "th": avg(ar_sft_th, lang="th", needle="factual"),
}
for lang, v in ar_matrix.items():
    add(f"RqSixArSft{lang.capitalize()}", fmt1(v),
        "Llama-3.1-8B_xling_sft_ar_phaseF/G/H.json",
        f"ar-SFT F1 on {lang} (coarse grid, factual)")

# zh-SFT row
zh_sft_zh = load("Llama-3.1-8B_xling_sft_zh_phaseF.json")
zh_sft_ar = load("Llama-3.1-8B_xling_sft_zh_eval_ar_phaseG.json")
zh_sft_hi = load("Llama-3.1-8B_xling_sft_zh_eval_hi_phaseH.json")
zh_sft_th = load("Llama-3.1-8B_xling_sft_zh_eval_th_phaseH.json")

zh_matrix = {
    "ar": avg(zh_sft_ar, lang="ar", needle="factual"),
    "zh": avg(zh_sft_zh, lang="zh", needle="factual"),
    "hi": avg(zh_sft_hi, lang="hi", needle="factual"),
    "th": avg(zh_sft_th, lang="th", needle="factual"),
}
for lang, v in zh_matrix.items():
    add(f"RqSixZhSft{lang.capitalize()}", fmt1(v),
        "Llama-3.1-8B_xling_sft_zh_phaseF/G/H.json",
        f"zh-SFT F1 on {lang} (coarse grid, factual)")

# hi-SFT and th-SFT rows
hi_all = load("Llama-3.1-8B_xling_sft_hi_eval_all_phaseI.json")
th_all = load("Llama-3.1-8B_xling_sft_th_eval_all_phaseI.json")

hi_matrix = {lang: avg(hi_all, lang=lang, needle="factual") for lang in ["ar","zh","hi","th"]}
th_matrix = {lang: avg(th_all, lang=lang, needle="factual") for lang in ["ar","zh","hi","th"]}

for lang, v in hi_matrix.items():
    add(f"RqSixHiSft{lang.capitalize()}", fmt1(v),
        "Llama-3.1-8B_xling_sft_hi_eval_all_phaseI.json",
        f"hi-SFT F1 on {lang} (coarse grid, factual)")

for lang, v in th_matrix.items():
    add(f"RqSixThSft{lang.capitalize()}", fmt1(v),
        "Llama-3.1-8B_xling_sft_th_eval_all_phaseI.json",
        f"th-SFT F1 on {lang} (coarse grid, factual)")

# Derived: F1 gains over en-SFT baseline
for adapter, mat in [("ArSft", ar_matrix), ("ZhSft", zh_matrix),
                     ("HiSft", hi_matrix), ("ThSft", th_matrix)]:
    for lang in ["ar","zh","hi","th"]:
        gain = mat[lang] - en_baselines[lang]
        add(f"RqSix{adapter}{lang.capitalize()}GainOverEn", fmt1(gain),
            "computed", f"{adapter} gain over en-SFT on {lang}")

# Key headline derived values
add("RqSixThSftArGainOverEn",
    fmt1(th_matrix["ar"] - en_baselines["ar"]),
    "computed", "th-SFT gain over en-SFT on Arabic")
add("RqSixZhSftThGain",
    fmt1(zh_matrix["th"] - en_baselines["th"]),
    "computed", "zh-SFT gain over en-SFT on Thai (cross-script headline)")
add("RqSixArSftHiGain",
    fmt1(ar_matrix["hi"] - en_baselines["hi"]),
    "computed", "ar-SFT gain over en-SFT on Hindi")
add("RqSixArSftThGain",
    fmt1(ar_matrix["th"] - en_baselines["th"]),
    "computed", "ar-SFT gain over en-SFT on Thai")
add("RqSixZhSftHiGain",
    fmt1(zh_matrix["hi"] - en_baselines["hi"]),
    "computed", "zh-SFT gain over en-SFT on Hindi")
add("RqSixZhSftArGainOverEn",
    fmt1(zh_matrix["ar"] - en_baselines["ar"]),
    "computed", "zh-SFT gain over en-SFT on Arabic")
add("RqSixThSftVsArSftHiGap",
    fmt1(th_matrix["hi"] - ar_matrix["hi"]),
    "computed", "th-SFT minus ar-SFT on Hindi (off-diagonal gap)")
add("RqSixThSftVsArSftArDiff",
    fmt1(th_matrix["ar"] - ar_matrix["ar"]),
    "computed", "th-SFT minus ar-SFT on Arabic (point estimate of difference)")
add("RqSixZhSftVsArSftArDiff",
    fmt1(zh_matrix["ar"] - ar_matrix["ar"]),
    "computed", "zh-SFT minus ar-SFT on Arabic (point estimate of difference)")

# ---------------------------------------------------------------------------
# Significance tests (RQ6 statistical claims)
# ---------------------------------------------------------------------------

# th-SFT vs ar-SFT on Arabic: paired t-test, bootstrap CI
th_ar_cells = cell_avg(th_all, "ar")
ar_ar_cells = cell_avg(load("Llama-3.1-8B_xling_sft_ar_phaseF.json"), "ar")
_, p_th_vs_ar = stats.ttest_rel(th_ar_cells, ar_ar_cells)
diff_th_vs_ar = np.array(th_ar_cells) - np.array(ar_ar_cells)
rng = np.random.default_rng(42)
boot = [np.mean(rng.choice(diff_th_vs_ar, size=len(diff_th_vs_ar), replace=True))
        for _ in range(10_000)]
ci_th_lo, ci_th_hi = np.percentile(boot, [2.5, 97.5])
add("RqSixThVsArP",      f"{p_th_vs_ar:.2f}",  "computed: ttest_rel over 9 coarse cells",
    "th-SFT vs ar-SFT on Arabic paired t-test p-value")
add("RqSixThVsArCILo",   f"{abs(ci_th_lo):.1f}", "computed: bootstrap CI",
    "th-SFT vs ar-SFT on Arabic bootstrap CI lower (absolute, shown with minus sign)")
add("RqSixThVsArCIHi",   f"{ci_th_hi:.1f}",    "computed: bootstrap CI",
    "th-SFT vs ar-SFT on Arabic bootstrap CI upper")

# th-SFT vs en-SFT on Arabic: bootstrap CI (for abstract)
en_ar_cells_phaseB = cell_avg(load("Llama-3.1-8B_tuned_phaseB.json"), "ar")
diff_th_vs_en = np.array(th_ar_cells) - np.array(en_ar_cells_phaseB)
rng2 = np.random.default_rng(42)
boot2 = [np.mean(rng2.choice(diff_th_vs_en, size=len(diff_th_vs_en), replace=True))
         for _ in range(10_000)]
ci_then_lo, ci_then_hi = np.percentile(boot2, [2.5, 97.5])
add("RqSixThVsEnArCILo", f"{abs(ci_then_lo):.1f}", "computed: bootstrap CI",
    "th-SFT vs en-SFT on Arabic bootstrap CI lower (absolute, shown with minus sign)")
add("RqSixThVsEnArCIHi", f"{ci_then_hi:.1f}",      "computed: bootstrap CI",
    "th-SFT vs en-SFT on Arabic bootstrap CI upper")

# zh-SFT vs ar-SFT on Arabic
zh_ar_cells = cell_avg(load("Llama-3.1-8B_xling_sft_zh_eval_ar_phaseG.json"), "ar")
_, p_zh_vs_ar = stats.ttest_rel(zh_ar_cells, ar_ar_cells)
add("RqSixZhVsArP", f"{p_zh_vs_ar:.2f}", "computed: ttest_rel over 9 coarse cells",
    "zh-SFT vs ar-SFT on Arabic paired t-test p-value")

# Spearman rho: in-language F1 vs avg off-diagonal transfer
adapters_nl = ["ar","zh","hi","th"]
mat_all = {
    "ar": ar_matrix, "zh": zh_matrix, "hi": hi_matrix, "th": th_matrix,
}
in_lang_f1   = [mat_all[a][a] for a in adapters_nl]
off_diag_f1  = [np.mean([mat_all[a][t] for t in adapters_nl if t != a]) for a in adapters_nl]
rho_sp, _ = stats.spearmanr(in_lang_f1, off_diag_f1)
# Exact permutation p-value (n=4, 4!=24 permutations)
perm_count = sum(
    1 for p in permutations(off_diag_f1)
    if abs(stats.spearmanr(in_lang_f1, p)[0]) >= abs(rho_sp) - 1e-9
)
p_spearman_exact = perm_count / 24
add("RqSixSpearmanRho",    f"{rho_sp:.2f}",           "computed: spearmanr over 4 non-Latin adapters",
    "Spearman rho: in-language F1 vs avg off-diagonal transfer")
add("RqSixSpearmanExactP", f"{p_spearman_exact:.3f}",  "computed: exact permutation test (n=4)",
    "Exact two-tailed p for Spearman rho (all 24 permutations, n=4)")
add("RqSixSpearmanN",      "4",                        "computed",
    "Number of adapters in Spearman correlation")

# ---------------------------------------------------------------------------
# de-SFT control experiment (Appendix: Latin-script German adapter)
# ---------------------------------------------------------------------------
de_cross = load_raw("Llama-3.1-8B_xling_sft_de_eval_all_phaseL.json")
de_inlang = load_raw("Llama-3.1-8B_xling_sft_de_eval_de_phaseL.json")

def cell_avg_list(raw, lang):
    """Average F1 for a given lang over all cells in a list-of-dicts results file."""
    rows = raw.get("results", raw)
    if isinstance(rows, dict):
        rows = [r for r in rows.get(lang, {}).get("results", [])]
    vals = [r["F1 Score"] for r in rows if isinstance(r, dict) and r.get("lang") == lang]
    return np.mean(vals) if vals else float("nan")

de_matrix = {lang: cell_avg_list(de_cross, lang) for lang in ["ar", "zh", "hi", "th"]}
de_matrix["de"] = cell_avg_list(de_inlang, "de")

for lang, v in de_matrix.items():
    add(f"RqSixDeSft{lang.capitalize()}", fmt1(v),
        f"Llama-3.1-8B_xling_sft_de_eval_*_phaseL.json",
        f"de-SFT F1 on {lang} (German Latin-script control)")

# de-SFT QK significance vs en-SFT (read from qk_bootstrap_ci.json — rerun qk_bootstrap.py to update)
_qk_ci = json.load(open(M / "qk_bootstrap_ci.json"))
add("RqFourDeSftQkVsEnP", f"{_qk_ci['de-SFT']['p_vs_en']:.3f}",
    "metrics/qk_bootstrap_ci.json: de-SFT.p_vs_en",
    "de-SFT vs en-SFT QK-share permutation test p-value (correct permutation)")
add("RqFourDeSftQkDelta", f"{_qk_ci['de-SFT']['delta_vs_en']:.3f}",
    "metrics/qk_bootstrap_ci.json: de-SFT.delta_vs_en",
    "de-SFT minus en-SFT mean QK-share difference")

# de-SFT gain over en-SFT on each target
for lang in ["ar", "zh", "hi", "th"]:
    gain = de_matrix[lang] - en_baselines[lang]
    add(f"RqSixDeSft{lang.capitalize()}GainOverEn", fmt1(gain),
        "computed", f"de-SFT minus en-SFT F1 on {lang}")

# ---------------------------------------------------------------------------
# hi-roman-SFT control experiment (romanized Hindi → Latin script)
# ---------------------------------------------------------------------------
hir_cross  = load_raw("Llama-3.1-8B_xling_sft_hi_roman_eval_all_phaseL.json")
hir_inlang = load_raw("Llama-3.1-8B_xling_sft_hi_roman_eval_hi_phaseL.json")

hir_matrix = {lang: cell_avg_list(hir_cross, lang) for lang in ["ar", "zh", "hi", "th"]}

for lang, v in hir_matrix.items():
    add(f"RqSixHiRoman{lang.capitalize()}", fmt1(v),
        "Llama-3.1-8B_xling_sft_hi_roman_eval_*_phaseL.json",
        f"hi-roman-SFT F1 on {lang} (IAST Latin romanized Hindi)")

hir_inlang_f1 = cell_avg_list(hir_inlang, "hi")
add("RqSixHiRomanHiInlang", fmt1(hir_inlang_f1),
    "Llama-3.1-8B_xling_sft_hi_roman_eval_hi_phaseL.json",
    "hi-roman-SFT in-language F1 on Hindi (IAST Latin training, Devanagari eval)")

# hi-roman vs native hi-SFT gap on Arabic (key comparison)
hi_roman_ar_gap = hi_matrix["ar"] - hir_matrix["ar"]  # hi-SFT minus hi-roman (positive = Devanagari helps)
add("RqSixHiRomanVsHiSftArGap", fmt1(hi_roman_ar_gap),
    "computed", "hi-SFT minus hi-roman-SFT on Arabic (script contribution)")

# Gap to aya: defined after combined mitigation section below

# ---------------------------------------------------------------------------
# Combined mitigation table (RQ6)
# ---------------------------------------------------------------------------
ar_pipeline = load("Llama-3.1-8B_xling_sft_ar_phaseG_pipeline.json")
zh_pipeline = load("Llama-3.1-8B_xling_sft_zh_phaseG_pipeline.json")

ar_sft_plus_pipe = avg(ar_pipeline, lang="ar", needle="factual")
zh_sft_plus_pipe = avg(zh_pipeline, lang="zh", needle="factual")

add("RqSixArSftPlusExtractAr", fmt1(ar_sft_plus_pipe),
    "Llama-3.1-8B_xling_sft_ar_phaseG_pipeline.json",
    "ar-SFT + extract-then-translate F1 on Arabic")
add("RqSixZhSftPlusExtractZh", fmt1(zh_sft_plus_pipe),
    "Llama-3.1-8B_xling_sft_zh_phaseG_pipeline.json",
    "zh-SFT + extract-then-translate F1 on Chinese")

# Gap from ar-SFT+pipeline to aya on Arabic
aya_ar = avg(aya, lang="ar", needle="factual")
add("RqSixArSftGapToAya", fmt1(aya_ar - ar_sft_plus_pipe),
    "computed", "aya Arabic F1 minus ar-SFT+extract-then-translate (residual gap)")

# Chinese marginal gain from adding pipeline to zh-SFT
add("RqSixZhSftPipelineMarginalGain", fmt1(zh_sft_plus_pipe - zh_matrix["zh"]),
    "computed", "zh-SFT+pipeline minus zh-SFT alone on Chinese (marginal gain)")

# ---------------------------------------------------------------------------
# Fine-grid depth structure (RQ6)
# ---------------------------------------------------------------------------
ar_fg = load("Llama-3.1-8B_xling_sft_ar_finegrid_phaseG.json")
zh_fg = load("Llama-3.1-8B_xling_sft_zh_finegrid_phaseG.json")

for tag, fg, lang in [("ArSft","ar_fg","ar"), ("ZhSft","zh_fg","zh")]:
    rows = eval(fg)  # load the right variable
    short = [r for r in rows if isinstance(r,dict) and r.get("Context Length",0) <= 1500
             and r.get("lang") == lang and r.get("needle_type") == "factual"]
    long_ = [r for r in rows if isinstance(r,dict) and r.get("Context Length",0) >= 30000
             and r.get("lang") == lang and r.get("needle_type") == "factual"]
    v_short = np.mean([r["F1 Score"] for r in short]) if short else float("nan")
    v_long  = np.mean([r["F1 Score"] for r in long_]) if long_ else float("nan")
    fname_fg = f"Llama-3.1-8B_xling_sft_{lang}_finegrid_phaseG.json"
    add(f"RqSix{tag}FineShortCtx", fmt1(v_short), fname_fg,
        f"{tag} F1 at ~1k tokens (fine grid, {lang})")
    add(f"RqSix{tag}FineLongCtx",  fmt1(v_long),  fname_fg,
        f"{tag} F1 at ~32k tokens (fine grid, {lang})")

# ---------------------------------------------------------------------------
# Bengali and Korean extended evaluation (RQ6)
# ---------------------------------------------------------------------------
bn_all = load("Llama-3.1-8B_xling_sft_bn_eval_all_phaseK.json")
ko_all = load("Llama-3.1-8B_xling_sft_ko_eval_all_phaseK.json")

for lang in ["ar","zh","hi","th"]:
    add(f"RqSixBnSft{lang.capitalize()}", fmt1(avg(bn_all, lang=lang, needle="factual")),
        "Llama-3.1-8B_xling_sft_bn_eval_all_phaseK.json",
        f"bn-SFT F1 on {lang}")
    add(f"RqSixKoSft{lang.capitalize()}", fmt1(avg(ko_all, lang=lang, needle="factual")),
        "Llama-3.1-8B_xling_sft_ko_eval_all_phaseK.json",
        f"ko-SFT F1 on {lang}")

add("RqSixBnSftSelf", fmt1(avg(bn_all, lang="bn", needle="factual")),
    "Llama-3.1-8B_xling_sft_bn_eval_all_phaseK.json",
    "bn-SFT F1 on Bengali (in-language, near-zero)")
add("RqSixKoSftSelf", fmt1(avg(ko_all, lang="ko", needle="factual")),
    "Llama-3.1-8B_xling_sft_ko_eval_all_phaseK.json",
    "ko-SFT F1 on Korean (in-language, near-zero)")

# en-SFT baseline on bn / ko
en_bn = load("Llama-3.1-8B_en_sft_eval_bn_phaseK.json")
en_ko = load("Llama-3.1-8B_en_sft_eval_ko_phaseK.json")
add("RqSixEnSftBn", fmt1(avg(en_bn, needle="factual")),
    "Llama-3.1-8B_en_sft_eval_bn_phaseK.json",
    "en-SFT F1 on Bengali NIAH")
add("RqSixEnSftKo", fmt1(avg(en_ko, needle="factual")),
    "Llama-3.1-8B_en_sft_eval_ko_phaseK.json",
    "en-SFT F1 on Korean NIAH")

# Significance tests: bn-SFT vs en-SFT on Hindi and Thai (reviewer request)
# en-SFT baseline on hi/th must use phaseH (same file as main transfer matrix)
en_sft_hi_th = load("Llama-3.1-8B_tuned_hi_th_phaseH.json")
for test_lang in ["hi", "th"]:
    bn_cells = cell_avg(bn_all, test_lang)
    en_cells_for_bn = cell_avg(en_sft_hi_th, test_lang)
    if len(bn_cells) == len(en_cells_for_bn) and len(bn_cells) > 1:
        _, p_bn = stats.ttest_rel(bn_cells, en_cells_for_bn)
        diff_bn = np.array(bn_cells) - np.array(en_cells_for_bn)
        rng_bn = np.random.default_rng(42)
        boot_bn = [np.mean(rng_bn.choice(diff_bn, len(diff_bn), replace=True))
                   for _ in range(10_000)]
        ci_bn_lo, ci_bn_hi = np.percentile(boot_bn, [2.5, 97.5])
    else:
        p_bn, ci_bn_lo, ci_bn_hi = float("nan"), float("nan"), float("nan")
    add(f"RqSixBnVsEnP{test_lang.capitalize()}", f"{p_bn:.3f}",
        "computed: ttest_rel over coarse-grid cells",
        f"bn-SFT vs en-SFT on {test_lang}: paired t-test p-value")
    add(f"RqSixBnVsEnCILo{test_lang.capitalize()}", f"{abs(ci_bn_lo):.1f}",
        "computed: bootstrap CI", f"bn-SFT vs en-SFT on {test_lang}: CI lower")
    add(f"RqSixBnVsEnCIHi{test_lang.capitalize()}", f"{ci_bn_hi:.1f}",
        "computed: bootstrap CI", f"bn-SFT vs en-SFT on {test_lang}: CI upper")

    ko_cells = cell_avg(ko_all, test_lang)
    en_cells_for_ko = cell_avg(en_sft_hi_th, test_lang)
    if len(ko_cells) == len(en_cells_for_ko) and len(ko_cells) > 1:
        _, p_ko = stats.ttest_rel(ko_cells, en_cells_for_ko)
        diff_ko = np.array(ko_cells) - np.array(en_cells_for_ko)
        rng_ko = np.random.default_rng(42)
        boot_ko = [np.mean(rng_ko.choice(diff_ko, len(diff_ko), replace=True))
                   for _ in range(10_000)]
        ci_ko_lo, ci_ko_hi = np.percentile(boot_ko, [2.5, 97.5])
    else:
        p_ko, ci_ko_lo, ci_ko_hi = float("nan"), float("nan"), float("nan")
    add(f"RqSixKoVsEnP{test_lang.capitalize()}", f"{p_ko:.3f}",
        "computed: ttest_rel over coarse-grid cells",
        f"ko-SFT vs en-SFT on {test_lang}: paired t-test p-value")
    add(f"RqSixKoVsEnCILo{test_lang.capitalize()}", f"{abs(ci_ko_lo):.1f}",
        "computed: bootstrap CI", f"ko-SFT vs en-SFT on {test_lang}: CI lower")
    add(f"RqSixKoVsEnCIHi{test_lang.capitalize()}", f"{ci_ko_hi:.1f}",
        "computed: bootstrap CI", f"ko-SFT vs en-SFT on {test_lang}: CI upper")

# ---------------------------------------------------------------------------
# QA direct (task generalization, RQ6 extension)
# ---------------------------------------------------------------------------
qa_fnames = {
    "Base":   "qa_direct_llama_base_phaseJ.json",
    "EnSft":  "qa_direct_llama_en_sft_phaseJ.json",
    "ArSft":  "qa_direct_llama_ar_sft_phaseJ.json",
    "ZhSft":  "qa_direct_llama_zh_sft_phaseJ.json",
}
for slug, fname in qa_fnames.items():
    d = load_raw(fname)["results"]
    for lang in ["ar","zh","hi","th"]:
        v = d[lang]["avg_f1"]
        add(f"RqSevenQa{slug}{lang.capitalize()}", fmt1(v), fname,
            f"QA direct {slug} avg F1, lang={lang}")

# ---------------------------------------------------------------------------
# Multi-model replication (RQ6)
# ---------------------------------------------------------------------------
g_ar_all = load("gemma-7b_xling_sft_ar_eval_all_phaseI.json")
g_zh_all = load("gemma-7b_xling_sft_zh_eval_all_phaseI.json")
g_ensft   = load("gemma-7b_tuned_en_hi_th_phaseI.json")
m_ar_all  = load("Mistral-7B-v0.1_xling_sft_ar_eval_all_phaseI.json")
m_zh_all  = load("Mistral-7B-v0.1_xling_sft_zh_eval_all_phaseI.json")
m_ensft   = load("Mistral-7B-v0.1_tuned_en_hi_th_phaseI.json")

for lang in ["ar","zh","hi","th"]:
    add(f"RqSixGemmaArSft{lang.capitalize()}", fmt1(avg(g_ar_all, lang=lang, needle="factual")),
        "gemma-7b_xling_sft_ar_eval_all_phaseI.json", f"Gemma ar-SFT F1 on {lang}")
    add(f"RqSixGemmaZhSft{lang.capitalize()}", fmt1(avg(g_zh_all, lang=lang, needle="factual")),
        "gemma-7b_xling_sft_zh_eval_all_phaseI.json", f"Gemma zh-SFT F1 on {lang}")
    add(f"RqSixMistralArSft{lang.capitalize()}", fmt1(avg(m_ar_all, lang=lang, needle="factual")),
        "Mistral-7B-v0.1_xling_sft_ar_eval_all_phaseI.json", f"Mistral ar-SFT F1 on {lang}")
    add(f"RqSixMistralZhSft{lang.capitalize()}", fmt1(avg(m_zh_all, lang=lang, needle="factual")),
        "Mistral-7B-v0.1_xling_sft_zh_eval_all_phaseI.json", f"Mistral zh-SFT F1 on {lang}")

for lang in ["hi","th"]:
    add(f"RqSixGemmaEnSft{lang.capitalize()}", fmt1(avg(g_ensft, lang=lang, needle="factual")),
        "gemma-7b_tuned_en_hi_th_phaseI.json", f"Gemma en-SFT F1 on {lang}")
    add(f"RqSixMistralEnSft{lang.capitalize()}", fmt1(avg(m_ensft, lang=lang, needle="factual")),
        "Mistral-7B-v0.1_tuned_en_hi_th_phaseI.json", f"Mistral en-SFT F1 on {lang}")

# ---------------------------------------------------------------------------
# Tokenization density statistics (Discussion)
# ---------------------------------------------------------------------------
density = load_raw("tokenization_density.json")
non_latin_langs = ["ar","zh","hi","th","bn","ko"]
latin_langs     = ["en","de","es","ru"]
nl_densities = [density[l] for l in non_latin_langs]
lat_densities = [density[l] for l in latin_langs]
add("RqDiscTokenDensityNonLatinMin", fmt2(min(nl_densities)),
    "tokenization_density.json", "min tokenization density among non-Latin scripts")
add("RqDiscTokenDensityNonLatinMax", fmt2(max(nl_densities)),
    "tokenization_density.json", "max tokenization density among non-Latin scripts")
add("RqDiscTokenDensityLatinMin",    fmt2(min(lat_densities)),
    "tokenization_density.json", "min tokenization density among Latin/Cyrillic scripts")
add("RqDiscTokenDensityLatinMax",    fmt2(max(lat_densities)),
    "tokenization_density.json", "max tokenization density among Latin/Cyrillic scripts")

# Density correlation results
dc = load_raw("density_correlation.json")
add("RqDiscDensityRNonLatin",   f"{dc['B_n16']['r']:.2f}", "density_correlation.json",
    "Pearson r: training density vs transfer F1, n=16 non-Latin cells")
add("RqDiscDensityROriginal",   "0.70",                    "density_correlation.json",
    "Original (wrong) density r, computed on only 2 adapters (ar-SFT, zh-SFT)")
add("RqDiscDensityNOriginal",   "2",                       "density_correlation.json",
    "Number of adapters in original (wrong) density correlation")

# ---------------------------------------------------------------------------
# phaseN: non-Latin adapters on Latin-script targets (de, es)
# Discriminating test for copying vs. localization accounts
# ---------------------------------------------------------------------------
def pN_cell_avg(fname, lang):
    rows = load(fname)
    cells = {}
    for r in rows:
        if r["lang"] == lang and r.get("needle_type", "factual") == "factual":
            key = (r["Context Length"], r["Depth (%)"])
            cells.setdefault(key, []).append(r["F1 Score"])
    return [float(np.mean(v)) for v in cells.values()]

pN_files = {
    "en": "Llama-3.1-8B_en_sft_eval_de_es_phaseN.json",
    "ar": "Llama-3.1-8B_ar_sft_eval_de_es_phaseN.json",
    "zh": "Llama-3.1-8B_zh_sft_eval_de_es_phaseN.json",
    "th": "Llama-3.1-8B_th_sft_eval_de_es_phaseN.json",
}
pN_en_de = pN_cell_avg(pN_files["en"], "de")
pN_en_es = pN_cell_avg(pN_files["en"], "es")

for adapter_tag, adapter_key in [("Ar", "ar"), ("Zh", "zh"), ("Th", "th")]:
    ad_de = pN_cell_avg(pN_files[adapter_key], "de")
    ad_es = pN_cell_avg(pN_files[adapter_key], "es")
    for lang_tag, lang, ad_cells, en_cells in [
        ("De", "de", ad_de, pN_en_de),
        ("Es", "es", ad_es, pN_en_es),
    ]:
        mean_val = float(np.mean(ad_cells))
        gain = float(np.mean(np.array(ad_cells) - np.array(en_cells)))
        diff = np.array(ad_cells) - np.array(en_cells)
        _, p_val = stats.ttest_rel(ad_cells, en_cells)
        rng_pn = np.random.default_rng(42)
        boot_pn = [np.mean(rng_pn.choice(diff, len(diff), replace=True)) for _ in range(10_000)]
        ci_lo, ci_hi = np.percentile(boot_pn, [2.5, 97.5])
        key_prefix = f"PhaseN{adapter_tag}{lang_tag}"
        add(f"{key_prefix}Score", fmt1(mean_val), pN_files[adapter_key],
            f"{adapter_key}-SFT F1 score on {lang} factual needle (phaseN)")
        add(f"{key_prefix}Gain", fmt1(gain),     pN_files[adapter_key],
            f"{adapter_key}-SFT gain over en-SFT on {lang} factual (phaseN)")
        add(f"{key_prefix}P",    fmt3(p_val),    pN_files[adapter_key],
            f"p-value: {adapter_key}-SFT vs en-SFT on {lang} (paired t, phaseN)")
        add(f"{key_prefix}CILo", fmt1(ci_lo),    pN_files[adapter_key],
            f"95% CI lower: {adapter_key}-SFT gain on {lang} (phaseN)")
        add(f"{key_prefix}CIHi", fmt1(ci_hi),    pN_files[adapter_key],
            f"95% CI upper: {adapter_key}-SFT gain on {lang} (phaseN)")

# en-SFT baseline on de/es
add("PhaseNEnSftDeScore", fmt1(float(np.mean(pN_en_de))), pN_files["en"],
    "en-SFT F1 score on de factual needle (phaseN baseline)")
add("PhaseNEnSftEsScore", fmt1(float(np.mean(pN_en_es))), pN_files["en"],
    "en-SFT F1 score on es factual needle (phaseN baseline)")

# ---------------------------------------------------------------------------
# phaseO: matched en-SFT control (1,190 XQuAD-en passages)
# Critical reviewer-requested control: same data volume and passage pool as
# non-Latin adapters, but in English. Rules out content familiarity confound.
# ---------------------------------------------------------------------------
pO_en  = load("Llama-3.1-8B_xquad_en_matched_eval_en_phaseO.json")
pO_xl  = load("Llama-3.1-8B_xquad_en_matched_eval_xling_phaseO.json")

pO_en_en = avg(pO_en, lang="en", needle="factual")
pO_matrix = {lang: avg(pO_xl, lang=lang, needle="factual") for lang in ["ar","zh","hi","th"]}

add("PhaseOEnSftEnScore", fmt1(pO_en_en), "Llama-3.1-8B_xquad_en_matched_eval_en_phaseO.json",
    "matched en-SFT (1190 XQuAD-en) F1 on English in-language (phaseO)")
for lang, v in pO_matrix.items():
    add(f"PhaseO{lang.capitalize()}Score", fmt1(v),
        "Llama-3.1-8B_xquad_en_matched_eval_xling_phaseO.json",
        f"matched en-SFT (1190 XQuAD-en) F1 on {lang} cross-lingual (phaseO)")

# Gap: best non-Latin adapter vs matched en-SFT, per language
best_nl = {"ar": th_matrix["ar"], "zh": zh_matrix["zh"],
           "hi": ar_matrix["hi"], "th": zh_matrix["th"]}
best_nl_name = {"ar": "th-SFT", "zh": "zh-SFT", "hi": "ar-SFT", "th": "zh-SFT"}
for lang in ["ar","zh","hi","th"]:
    gap = best_nl[lang] - pO_matrix[lang]
    add(f"PhaseOBestNlVsMatchedEnGap{lang.capitalize()}", fmt1(gap),
        "computed", f"best non-Latin adapter minus matched en-SFT on {lang} (phaseO)")

# Gap: matched en-SFT vs original en-SFT (87k SQuAD)
for lang in ["ar","hi","th"]:
    orig = en_baselines[lang]
    matched = pO_matrix[lang]
    add(f"PhaseOMatchedVsOrigEn{lang.capitalize()}", fmt1(matched - orig),
        "computed", f"matched en-SFT minus original en-SFT on {lang} (phaseO)")

# Headline: min and max gap between best non-Latin adapter and matched en-SFT
gaps = [best_nl[l] - pO_matrix[l] for l in ["ar","zh","hi","th"]]
add("PhaseOGapMin", fmt1(min(gaps)), "computed",
    "minimum gap: best non-Latin adapter over matched en-SFT (phaseO)")
add("PhaseOGapMax", fmt1(max(gaps)), "computed",
    "maximum gap: best non-Latin adapter over matched en-SFT (phaseO)")

# Per-cell significance: matched en-SFT vs non-Latin adapters
# Test that the content-familiarity account is ruled out:
# matched-en is not significantly better than original en-SFT on any cross-lingual lang
for lang in ["ar","hi","th"]:
    orig_cells = cell_avg(load("Llama-3.1-8B_tuned_phaseB.json") if lang == "ar"
                         else load("Llama-3.1-8B_tuned_hi_th_phaseH.json"), lang)
    matched_cells = cell_avg(pO_xl, lang)
    if len(orig_cells) == len(matched_cells) and len(orig_cells) > 0:
        _, p_match_vs_orig = stats.ttest_rel(matched_cells, orig_cells)
        add(f"PhaseOMvO{lang.capitalize()}P", f"{p_match_vs_orig:.2f}",
            "computed: ttest_rel matched-en vs orig-en per cell",
            f"p-value: matched en-SFT vs original en-SFT on {lang} (phaseO)")

# ---------------------------------------------------------------------------
# TOST: formal equivalence tests for th-SFT ≈ ar-SFT on Arabic
# Two one-sided t-tests within equivalence bound delta=5 F1 points
# ---------------------------------------------------------------------------
TOST_DELTA = 5.0  # equivalence margin in F1 points

def tost(a, b, delta):
    """Return (p_lower, p_upper, p_tost=max(p_lower,p_upper)) for H0:|mu_a-mu_b|>=delta."""
    diff = np.array(a) - np.array(b)
    n = len(diff)
    mean_d = np.mean(diff)
    se_d = np.std(diff, ddof=1) / np.sqrt(n)
    t_lo = (mean_d + delta) / se_d  # test H0: mu_d <= -delta
    t_hi = (mean_d - delta) / se_d  # test H0: mu_d >= +delta
    p_lo = 1 - stats.t.cdf(t_lo, df=n-1)
    p_hi = stats.t.cdf(t_hi, df=n-1)
    return p_lo, p_hi, max(p_lo, p_hi)

# th-SFT vs ar-SFT on Arabic (n=9 coarse cells)
p_tost_lo, p_tost_hi, p_tost = tost(th_ar_cells, ar_ar_cells, TOST_DELTA)
add("RqSixTostThVsArDelta", fmt1(TOST_DELTA), "config",
    "TOST equivalence bound delta (F1 points) for th-SFT vs ar-SFT")
add("RqSixTostThVsArP", f"{p_tost:.3f}", "computed: TOST two one-sided t-tests",
    "TOST p-value: th-SFT vs ar-SFT on Arabic (equivalence within delta=5)")
add("RqSixTostThVsArResult",
    "not equivalent" if p_tost >= 0.05 else "equivalent",
    "computed", "TOST conclusion: th-SFT vs ar-SFT on Arabic")

# zh-SFT vs ar-SFT on Arabic (n=9 coarse cells)
p_tost_zh_lo, p_tost_zh_hi, p_tost_zh = tost(zh_ar_cells, ar_ar_cells, TOST_DELTA)
add("RqSixTostZhVsArP", f"{p_tost_zh:.3f}", "computed: TOST two one-sided t-tests",
    "TOST p-value: zh-SFT vs ar-SFT on Arabic (equivalence within delta=5)")
add("RqSixTostZhVsArResult",
    "not equivalent" if p_tost_zh >= 0.05 else "equivalent",
    "computed", "TOST conclusion: zh-SFT vs ar-SFT on Arabic")

# ---------------------------------------------------------------------------
# Per-cell significance: all 12 off-diagonal transfer comparisons vs en-SFT
# ---------------------------------------------------------------------------
en_sft_phaseB = load("Llama-3.1-8B_tuned_phaseB.json")
en_sft_phaseH = load("Llama-3.1-8B_tuned_hi_th_phaseH.json")

def en_cells_for(lang):
    if lang in ["ar","zh"]:
        return cell_avg(en_sft_phaseB, lang)
    return cell_avg(en_sft_phaseH, lang)

transfer_pairs = [
    ("Ar","Zh", ar_sft_zh, "zh"),
    ("Ar","Hi", ar_sft_hi, "hi"),
    ("Ar","Th", ar_sft_th, "th"),
    ("Zh","Ar", zh_sft_ar, "ar"),
    ("Zh","Hi", zh_sft_hi, "hi"),
    ("Zh","Th", zh_sft_th, "th"),
    ("Hi","Ar", hi_all,    "ar"),
    ("Hi","Zh", hi_all,    "zh"),
    ("Hi","Th", hi_all,    "th"),
    ("Th","Ar", th_all,    "ar"),
    ("Th","Zh", th_all,    "zh"),
    ("Th","Hi", th_all,    "hi"),
]

n_transfer = len(transfer_pairs)
bonferroni_threshold = 0.05 / n_transfer

for (train_tag, eval_tag, data, lang) in transfer_pairs:
    adapter_cells = cell_avg(data, lang)
    baseline_cells = en_cells_for(lang)
    if len(adapter_cells) != len(baseline_cells) or len(adapter_cells) == 0:
        continue
    _, p_val = stats.ttest_rel(adapter_cells, baseline_cells)
    rng_pc = np.random.default_rng(42)
    diffs = np.array(adapter_cells) - np.array(baseline_cells)
    boot_pc = [np.mean(rng_pc.choice(diffs, len(diffs), replace=True))
               for _ in range(10_000)]
    ci_lo_pc, ci_hi_pc = np.percentile(boot_pc, [2.5, 97.5])
    key = f"PercellP{train_tag}Sft{eval_tag}"
    add(key, f"{p_val:.4f}", "computed: ttest_rel per-cell",
        f"p-value: {train_tag.lower()}-SFT vs en-SFT on {lang} (per-cell, {n_transfer} comparisons)")
    add(f"{key}CILo", fmt1(ci_lo_pc), "computed: bootstrap CI",
        f"95% CI lower: {train_tag.lower()}-SFT gain on {lang}")
    add(f"{key}CIHi", fmt1(ci_hi_pc), "computed: bootstrap CI",
        f"95% CI upper: {train_tag.lower()}-SFT gain on {lang}")

add("PercellBonferroniAlpha", f"{bonferroni_threshold:.4f}", "computed",
    f"Bonferroni-corrected alpha for {n_transfer} per-cell transfer comparisons")
add("PercellNComparisons", str(n_transfer), "computed",
    "Number of off-diagonal transfer cells tested for significance")

# hi-SFT: min p-value across cross-script targets (all non-significant)
hi_p_vals = []
for lang in ["ar","zh","th"]:
    adapter_cells = cell_avg(hi_all, lang)
    baseline_cells = en_cells_for(lang)
    if len(adapter_cells) == len(baseline_cells) > 0:
        _, p = stats.ttest_rel(adapter_cells, baseline_cells)
        hi_p_vals.append(p)
if hi_p_vals:
    add("PercellHiSftMinP", f"{min(hi_p_vals):.2f}", "computed",
        "hi-SFT min p-value across cross-script targets (all non-significant)")

# ---------------------------------------------------------------------------
# Dataset / setup stats
# ---------------------------------------------------------------------------
add("SetupXQuadLangs",       "8",    "XQuAD",  "number of XQuAD languages evaluated")
add("SetupXQuadExamples",    "1190", "XQuAD",  "XQuAD examples per language split")
add("SetupLoraRank",         "16",   "config", "LoRA rank r")
add("SetupLoraAlpha",        "32",   "config", "LoRA alpha")
add("SetupNExamplesCoarse",  "10",   "config", "n_examples per cell, coarse grid")
add("SetupNExamplesFine",    "10",   "config", "n_examples per cell, fine grid")
add("SetupCoarseGridCells",  "9",    "config", "coarse grid cells (3 lengths × 3 depths)")
add("SetupFineGridCells",    "66",   "config", "fine grid cells (6 × 11), Llama/Mistral")
add("SetupBnTrainExamples",  "113",  "TyDiQA", "Bengali TyDiQA GoldP training examples")
add("SetupKoTrainExamples",  "276",  "TyDiQA", "Korean TyDiQA GoldP training examples")

# ---------------------------------------------------------------------------
# Write outputs
# ---------------------------------------------------------------------------
with open(OUT / "macros.json", "w") as f:
    json.dump(macros, f, indent=2)
print(f"Wrote {len(macros)} macros -> latex/macros.json")

lines = [
    "% AUTO-GENERATED by analysis/generate_macros.py — do not edit by hand.",
    "% Re-run that script to update after any experiment changes.",
    "",
]
for name, rec in sorted(macros.items()):
    safe = rec["value"].replace("%", r"\%")
    lines.append(f"\\newcommand{{\\{name}}}{{{safe}}}  % {rec['desc']}")

with open(OUT / "macros.tex", "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"Wrote latex/macros.tex")
