"""Which outputs does Gao et al.'s (2025) error analysis describe? Their language-error rate is the share
of wrong answers W (their Sec. 2.1.3) whose language, by the Lingua detector, is the question's language.
We use their released definition (xquad_lang_detect.py; see lang_error) and compute that rate on our
reproduced outputs of BOTH their prompt templates (v1, v2), per model, mean over the 11 en-x languages, and compare with their Table 1.

Inputs: metrics/xmrc_<model>[-v1].json, data/gao2025_published.json (table1.lang_error_mean),
metrics/xmrc_summary.json (template whose F1 matches their scores, per language).
Outputs: metrics/gao_error_analysis.json, latex/v2_xmrc_errors.tex.
Run with .venv/bin/python (needs lingua-language-detector).
"""
import json
import re
import string
from pathlib import Path

from lingua import Language as L, LanguageDetectorBuilder

ROOT = Path(__file__).resolve().parent.parent
M = ROOT / "metrics"
X = ["de", "es", "vi", "zh", "hi", "ar", "el", "ro", "ru", "th", "tr"]
LANG = {"de": L.GERMAN, "es": L.SPANISH, "vi": L.VIETNAMESE, "zh": L.CHINESE, "hi": L.HINDI, "ar": L.ARABIC,
        "el": L.GREEK, "ro": L.ROMANIAN, "ru": L.RUSSIAN, "th": L.THAI, "tr": L.TURKISH}
LABEL = {"llama-3.1-base-8b": "Llama-3.1-8B", "llama-3.1-base-70b": "Llama-3.1-70B",
         "mistral-v0.3-base-7b": "Mistral-v0.3-7B", "qwen-2.5-base-7b": "Qwen-2.5-7B", "qwen-2.5-base-72b": "Qwen-2.5-72B",
         "deepseek-v2-lite-base-16b": "DeepSeek-V2-Lite", "gemma-2-base-9b": "Gemma-2-9B",
         "llama-3.1-instruct-8b": "Llama-3.1-8B-Inst.", "llama-3.1-instruct-70b": "Llama-3.1-70B-Inst.",
         "mistral-v0.3-instruct-7b": "Mistral-v0.3-7B-Inst.", "qwen-2.5-instruct-7b": "Qwen-2.5-7B-Inst.",
         "qwen-2.5-instruct-72b": "Qwen-2.5-72B-Inst.", "deepseek-v2-lite-chat-16b": "DeepSeek-V2-Lite-Chat",
         "gemma-2-it-9b": "Gemma-2-9B-it"}


def _norm(t):   # their normalize_answer (SQuAD)
    t = "".join(ch for ch in t.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", t).split())


def lang_error(samples, det):
    """Their xquad_lang_detect.py: among answers with EM = 0 and F1 < 0.5 against the English reference,
    skip those where the answer or the reference has no detected language (12-language Lingua detector);
    the rate is the share whose answer is in the question's language while the reference is English."""
    rates = []
    for l in X:
        err = total = 0
        for r in samples[l]:
            if _norm(r["answer"]) == _norm(r["ref"]) or r["f1"] >= 0.5:
                continue
            out_lang, ref_lang = det.detect_language_of(r["answer"]), det.detect_language_of(r["ref"])
            if not out_lang or not ref_lang:
                continue
            err += out_lang == LANG[l] and ref_lang == L.ENGLISH
            total += 1
        rates.append(100 * err / max(total, 1))
    return sum(rates) / len(rates)


def main():
    det = LanguageDetectorBuilder.from_languages(L.ENGLISH, *LANG.values()).build()   # their 12 languages
    pub = json.load(open(ROOT / "data" / "gao2025_published.json"))["table1"]
    summ = json.load(open(M / "xmrc_summary.json"))["models"]
    out = {}
    for m in LABEL:   # the models of their Table 1 (open models)
        rates = {v: lang_error(json.load(open(M / f"xmrc_{m}{'-v1' if v == 'v1' else ''}.json"))["samples"], det)
                 for v in ["v1", "v2"]}
        f1_tmpl = sorted(set(summ[m]["templates"].values()))
        out[m] = {"published": pub[m]["lang_error_mean"], "v1": rates["v1"], "v2": rates["v2"],
                  "closest": min(rates, key=lambda v: abs(rates[v] - pub[m]["lang_error_mean"])),
                  "f1_templates": f1_tmpl}
    # models whose published F1 matches only v1 outputs but whose published error rate is closer to v2
    out["_summary"] = {
        "n_models": len(LABEL),
        "n_closest_v2": sum(out[m]["closest"] == "v2" for m in LABEL),
        "n_f1_v1_err_v2": sum(out[m]["f1_templates"] == ["v1"] and out[m]["closest"] == "v2" for m in LABEL)}
    json.dump(out, open(M / "gao_error_analysis.json", "w"), indent=1)

    lines = [r"\begin{table}[t]", r"\centering\footnotesize\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{l r rr c}",
             r"\toprule", r"\textbf{Model} & \textbf{Publ.} & \textbf{v1} & \textbf{v2} & \textbf{F1 tmpl.} \\", r"\midrule"]
    for m, lab in LABEL.items():
        r = out[m]
        lines.append(f"{lab} & {r['published']:.2f} & {r['v1']:.1f} & {r['v2']:.1f} & {'/'.join(r['f1_templates'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Language-error rate as defined by their released script (share of wrong answers, EM $=0$ and F1 $<0.5$, "
              r"in the question's language, Lingua restricted to their 12 languages; mean "
              r"over the \XmrcNX{} languages) as published by \citet{gao-etal-2025-understanding} and on our outputs of their "
              r"two prompt templates. F1 tmpl.: template(s) whose outputs reproduce their published F1.}",
              r"\label{tab:xmrc_errors}", r"\end{table}"]
    (ROOT / "latex" / "v2_xmrc_errors.tex").write_text("\n".join(lines) + "\n")
    for m in LABEL:
        r = out[m]
        print(f"{m:28s} pub {r['published']:6.2f}  v1 {r['v1']:6.2f}  v2 {r['v2']:6.2f}  closest {r['closest']}  F1 {r['f1_templates']}")
    print(out["_summary"])


if __name__ == "__main__":
    main()
