# RETIRED (v1 pipeline): do not run. The paper is latex/main.tex; macros come from generate_macros_v2.py.
"""Apply macro substitutions to paper.tex."""
import re

with open("latex/paper.tex") as f:
    tex = f.read()

original = tex

def sub(old, new, label=""):
    global tex
    count = tex.count(old)
    if count == 0:
        print(f"  WARN: not found: {label!r}")
        return
    tex = tex.replace(old, new)
    print(f"  OK ({count}x): {label}")

# ==== tab:transfer_matrix ====
sub(
    "English SFT    & 18.6          & 33.5          & 27.6 & 28.1 \\\\",
    r"English SFT    & \RqSixEnSftAr{}& \RqSixEnSftZh{}& \RqSixEnSftHi{} & \RqSixEnSftTh{} \\",
    "transfer_matrix en-SFT row"
)
sub(
    r"ar-SFT         & \textbf{41.8} & 44.3          & 42.4 & 41.4 \\",
    r"ar-SFT         & \textbf{\RqSixArSftAr{}} & \RqSixArSftZh{}& \RqSixArSftHi{} & \RqSixArSftTh{} \\",
    "transfer_matrix ar-SFT row"
)
sub(
    r"zh-SFT         & 42.5          & \textbf{57.6} & 40.9 & 55.5 \\",
    r"zh-SFT         & \RqSixZhSftAr{}& \textbf{\RqSixZhSftZh{}} & \RqSixZhSftHi{} & \RqSixZhSftTh{} \\",
    "transfer_matrix zh-SFT row"
)
sub(
    r"hi-SFT         & 23.1          & 26.6          & \textbf{35.3} & 31.6 \\",
    r"hi-SFT         & \RqSixHiSftAr{}& \RqSixHiSftZh{}& \textbf{\RqSixHiSftHi{}} & \RqSixHiSftTh{} \\",
    "transfer_matrix hi-SFT row"
)
sub(
    r"th-SFT         & 45.1          & 48.5          & 52.0 & \textbf{63.4} \\",
    r"th-SFT         & \RqSixThSftAr{}& \RqSixThSftZh{}& \RqSixThSftHi{} & \textbf{\RqSixThSftTh{}} \\",
    "transfer_matrix th-SFT row"
)

# ==== tab:qk_share (CI only, NOT peak layer) ====
sub("en-SFT    & 0.344 $\\pm$ 0.015 & 22 \\\\", r"en-SFT    & $\RqFourQkCIEnSft{}$ & 22 \\", "qk_share en-SFT")
sub("ar-SFT    & 0.379 $\\pm$ 0.018$^{***}$ & 23 \\\\", r"ar-SFT    & $\RqFourQkCIArSft{}$$^{***}$ & 23 \\", "qk_share ar-SFT")
sub("zh-SFT    & 0.378 $\\pm$ 0.019$^{***}$ & 23 \\\\", r"zh-SFT    & $\RqFourQkCIZhSft{}$$^{***}$ & 23 \\", "qk_share zh-SFT")
sub("hi-SFT    & 0.380 $\\pm$ 0.018$^{***}$ & 22 \\\\", r"hi-SFT    & $\RqFourQkCIHiSft{}$$^{***}$ & 22 \\", "qk_share hi-SFT")
sub("th-SFT    & 0.385 $\\pm$ 0.018$^{***}$ & 18 \\\\", r"th-SFT    & $\RqFourQkCIThSft{}$$^{***}$ & 18 \\", "qk_share th-SFT")

# ==== tab:pipelines ====
sub("Base + extract-then-translate    & 26.3 & 18.6 \\\\", r"Base + extract-then-translate    & \RqFiveBaseExtractAr{} & \RqFiveBaseExtractZh{} \\", "pipelines base+extract")
sub("Base + translate-then-extract    & 16.3 & 11.9 \\\\", r"Base + translate-then-extract    & \RqFiveBaseTranslateAr{} & \RqFiveBaseTranslateZh{} \\", "pipelines base+translate")
sub("Tuned + extract-then-translate   & 39.8 & 40.1 \\\\", r"Tuned + extract-then-translate   & \RqFiveTunedExtractAr{} & \RqFiveTunedExtractZh{} \\", "pipelines tuned+extract")
sub("Tuned + translate-then-extract   & 25.8 & 22.5 \\\\", r"Tuned + translate-then-extract   & \RqFiveTunedTranslateAr{} & \RqFiveTunedTranslateZh{} \\", "pipelines tuned+translate")

# ==== tab:xling_sft ====
sub("English SFT (baseline)             & 18.6 & 33.5 \\\\", r"English SFT (baseline)             & \RqSixEnSftAr{} & \RqSixEnSftZh{} \\", "xling_sft en-SFT row")
sub("xling SFT (in-language)            & 41.8 & 57.6 \\\\", r"xling SFT (in-language)            & \RqSixArSftAr{} & \RqSixZhSftZh{} \\", "xling_sft in-lang row")
sub("xling SFT + extract-then-translate & 50.3 & 59.6 \\\\", r"xling SFT + extract-then-translate & \RqSixArSftPlusExtractAr{} & \RqSixZhSftPlusExtractZh{} \\", "xling_sft combined row")
sub("aya-expanse-8B (reference)         & 54.6 & 59.2 \\\\", r"aya-expanse-8B (reference)         & \RqTwoAyaAr{} & \RqTwoAyaZh{} \\", "xling_sft aya row")

# ==== tab:qa_direct ====
sub("Base (no SFT)  & 50.9 & 54.3 & 56.7 & 57.0 \\\\", r"Base (no SFT)  & \RqSevenQaBaseAr{} & \RqSevenQaBaseZh{} & \RqSevenQaBaseHi{} & \RqSevenQaBaseTh{} \\", "qa_direct base row")
sub("en-SFT         & 65.8 & 69.4 & 70.4 & 73.7 \\\\", r"en-SFT         & \RqSevenQaEnSftAr{} & \RqSevenQaEnSftZh{} & \RqSevenQaEnSftHi{} & \RqSevenQaEnSftTh{} \\", "qa_direct en-SFT row")
sub(r"ar-SFT         & \textbf{87.7} & 71.6 & 72.6 & 73.0 \\", r"ar-SFT         & \textbf{\RqSevenQaArSftAr{}} & \RqSevenQaArSftZh{} & \RqSevenQaArSftHi{} & \RqSevenQaArSftTh{} \\", "qa_direct ar-SFT row")
sub(r"zh-SFT         & 63.6 & \textbf{93.1} & 64.7 & 72.6 \\", r"zh-SFT         & \RqSevenQaZhSftAr{} & \textbf{\RqSevenQaZhSftZh{}} & \RqSevenQaZhSftHi{} & \RqSevenQaZhSftTh{} \\", "qa_direct zh-SFT row")

# ==== tab:gemma_transfer ====
sub(r"ar-SFT & \textbf{58.0} & 47.6 & 54.4 & 57.4 \\", r"ar-SFT & \textbf{\RqSixGemmaArSftAr{}} & \RqSixGemmaArSftZh{} & \RqSixGemmaArSftHi{} & \RqSixGemmaArSftTh{} \\", "gemma_transfer ar-SFT row")
sub(r"zh-SFT & 40.4 & \textbf{53.5} & 38.2 & 56.3 \\", r"zh-SFT & \RqSixGemmaZhSftAr{} & \textbf{\RqSixGemmaZhSftZh{}} & \RqSixGemmaZhSftHi{} & \RqSixGemmaZhSftTh{} \\", "gemma_transfer zh-SFT row")

# ==== tab:mistral_transfer ====
sub(r"ar-SFT & \textbf{29.0} & 32.8 & 23.8 & 28.2 \\", r"ar-SFT & \textbf{\RqSixMistralArSftAr{}} & \RqSixMistralArSftZh{} & \RqSixMistralArSftHi{} & \RqSixMistralArSftTh{} \\", "mistral_transfer ar-SFT row")
sub(r"zh-SFT & 21.1 & \textbf{41.8} & 21.8 & 30.2 \\", r"zh-SFT & \RqSixMistralZhSftAr{} & \textbf{\RqSixMistralZhSftZh{}} & \RqSixMistralZhSftHi{} & \RqSixMistralZhSftTh{} \\", "mistral_transfer zh-SFT row")

# ==== Appendix: Gemma/Mistral en-SFT baselines prose ====
sub(
    "For Gemma, the en-SFT baselines are 30.7 (hi) and 28.6 (th); for Mistral, 14.3 (hi) and 22.0 (th).",
    r"For Gemma, the en-SFT baselines are \RqSixGemmaEnSftHi{} (hi) and \RqSixGemmaEnSftTh{} (th); for Mistral, \RqSixMistralEnSftHi{} (hi) and \RqSixMistralEnSftTh{} (th).",
    "appendix Gemma/Mistral en-SFT baselines"
)

# ==== Abstract ====
sub(
    "A LoRA adapter trained on Thai extractive QA achieves 45.1 F1 on Arabic retrieval ---\nstatistically indistinguishable from an Arabic-trained adapter (41.8, $p=0.33$) and\n26.5 F1 points above English SFT ($p<0.01$, 95\\% CI [15.7, 36.5])",
    "A LoRA adapter trained on Thai extractive QA achieves \\RqSixThSftAr{} F1 on Arabic retrieval ---\nstatistically indistinguishable from an Arabic-trained adapter (\\RqSixArSftAr{}, $p=\\RqSixThVsArP{}$) and\n\\RqSixThSftArGainOverEn{} F1 points above English SFT ($p<0.01$, 95\\% CI [15.7, 36.5])",
    "abstract th-SFT ar (fixes nothing for CI, but fixes F1+p)"
)
# zh abstract — fixes wrong p=0.31 → macro (correct 0.83)
sub(
    "A Chinese-trained adapter similarly achieves 42.5 F1 on Arabic, matching the Arabic\nadapter itself ($p=0.31$), and improves Thai retrieval by 27 points without ever seeing\na Thai character.",
    "A Chinese-trained adapter similarly achieves \\RqSixZhSftAr{} F1 on Arabic, matching the Arabic\nadapter itself ($p=\\RqSixZhVsArP{}$), and improves Thai retrieval by \\RqSixZhSftThGainOverEn{} points without ever seeing\na Thai character.",
    "abstract zh-SFT (fixes wrong p=0.31)"
)
# QK range in abstract
sub(
    "(0.38--0.39 vs.\\ 0.34), indicating they learn span \\textit{localization}, not output\n\\textit{formatting}---a script-agnostic procedure that transfers;",
    "(\\RqFourQkNonLatinMin{}--\\RqFourQkNonLatinMax{} vs.\\ \\RqFourQkMeanEnSft{}), indicating they learn span \\textit{localization}, not output\n\\textit{formatting}---a script-agnostic procedure that transfers;",
    "abstract QK range"
)

# ==== Introduction ====
sub(
    "A LoRA adapter trained on 1,190 Thai extractive QA examples achieves 45.1 F1 on\nArabic retrieval---statistically indistinguishable from an Arabic-trained adapter\n(41.8, $p=0.33$) and 26.5 points above English SFT ($p<0.01$)---despite Thai and\nArabic sharing no vocabulary, grammar, or script.\nAn adapter trained on Chinese matches the Arabic adapter on Arabic retrieval (42.5\nvs.\\ 41.8, $p=0.83$) while simultaneously raising Thai retrieval by 27 points\nwithout ever seeing a Thai character.",
    "A LoRA adapter trained on 1,190 Thai extractive QA examples achieves \\RqSixThSftAr{} F1 on\nArabic retrieval---statistically indistinguishable from an Arabic-trained adapter\n(\\RqSixArSftAr{}, $p=\\RqSixThVsArP{}$) and \\RqSixThSftArGainOverEn{} points above English SFT ($p<0.01$)---despite Thai and\nArabic sharing no vocabulary, grammar, or script.\nAn adapter trained on Chinese matches the Arabic adapter on Arabic retrieval (\\RqSixZhSftAr{}\nvs.\\ \\RqSixArSftAr{}, $p=\\RqSixZhVsArP{}$) while simultaneously raising Thai retrieval by \\RqSixZhSftThGainOverEn{} points\nwithout ever seeing a Thai character.",
    "intro th/zh F1 values"
)
sub(
    "Thai and Chinese supervision each produce an Arabic adapter statistically indistinguishable\nfrom a purpose-built Arabic adapter ($p=0.33$ and $p=0.83$), while both surpass English\nSFT by 23--27 F1 points ($p<0.01$).",
    "Thai and Chinese supervision each produce an Arabic adapter statistically indistinguishable\nfrom a purpose-built Arabic adapter ($p=\\RqSixThVsArP{}$ and $p=\\RqSixZhVsArP{}$), while both surpass English\nSFT by \\RqSixThSftArGainOverEn{}--\\RqSixZhSftArGainOverEn{} F1 points ($p<0.01$).",
    "intro p-values paragraph"
)
sub(
    "Within-non-Latin variation tracks in-language adapter quality (Spearman $\\rho=1.00$, $n{=}4$):",
    "Within-non-Latin variation tracks in-language adapter quality (Spearman $\\rho=\\RqSixSpearmanRho{}$, $n{=}\\RqSixSpearmanN{}$):",
    "intro Spearman rho"
)

# ==== Contributions ====
sub(
    "A Thai-trained adapter\n        \\textit{matches} an Arabic-trained adapter on Arabic (45.1 vs.\\ 41.8, $p=0.33$);\n        zh-SFT improves Thai by 27.4 points with zero Thai training data.",
    "A Thai-trained adapter\n        \\textit{matches} an Arabic-trained adapter on Arabic (\\RqSixThSftAr{} vs.\\ \\RqSixArSftAr{}, $p=\\RqSixThVsArP{}$);\n        zh-SFT improves Thai by \\RqSixZhSftThGainOverEn{} points with zero Thai training data.",
    "contrib bullet 1: th/ar F1"
)
sub(
    "non-Latin adapters show the \\textit{opposite} pattern (0.38--0.39), concentrating\n        on attention projections.",
    "non-Latin adapters show the \\textit{opposite} pattern (\\RqFourQkNonLatinMin{}--\\RqFourQkNonLatinMax{}), concentrating\n        on attention projections.",
    "contrib bullet 3: QK range"
)
sub(
    "off-diagonal transfer rank perfectly tracks in-language F1 across all\n        four non-Latin adapters (Spearman $\\rho=1.00$, exact $p=0.083$, $n{=}4$), while the\n        LoRA weight-update type is identical for all four (QK share 0.378--0.385, all pairwise\n        $p>0.43$).",
    "off-diagonal transfer rank perfectly tracks in-language F1 across all\n        four non-Latin adapters (Spearman $\\rho=\\RqSixSpearmanRho{}$, exact $p=\\RqSixSpearmanExactP{}$, $n{=}\\RqSixSpearmanN{}$), while the\n        LoRA weight-update type is identical for all four (QK share \\RqFourQkNonLatinMin{}--\\RqFourQkNonLatinMax{}, all pairwise\n        $p>0.43$).",
    "contrib bullet 4: Spearman + QK"
)
sub(
    "combining in-language SFT with extract-then-translate closes Arabic\n        performance within 4.3 F1 points of a purpose-built multilingual model (aya-expanse).",
    "combining in-language SFT with extract-then-translate closes Arabic\n        performance within \\RqSixArSftGapToAya{} F1 points of a purpose-built multilingual model (aya-expanse).",
    "contrib bullet 6: gap to aya"
)

# ==== RQ4 prose ====
sub(
    "The QK-share gap (0.38--0.39 for non-Latin adapters vs.\\ 0.34 for en-SFT) provides a",
    "The QK-share gap (\\RqFourQkNonLatinMin{}--\\RqFourQkNonLatinMax{} for non-Latin adapters vs.\\ \\RqFourQkMeanEnSft{} for en-SFT) provides a",
    "RQ4 QK-share gap prose"
)

# ==== RQ5 prose ====
sub(
    "extract-then-translate achieves average F1 of 40.0 versus\n24.1 for translate-then-extract; for the base model, 22.5 versus 14.1.",
    "extract-then-translate achieves average F1 of \\RqFiveTunedExtractAvg{} versus\n\\RqFiveTunedTranslateAvg{} for translate-then-extract; for the base model, \\RqFiveBaseExtractAvg{} versus \\RqFiveBaseTranslateAvg{}.",
    "RQ5 extract vs translate averages"
)
sub(
    "The English-SFT adapter adds approximately 17.5 F1 on top of extract-then-translate (40.0\nvs.\\ 22.5) and 10.0 F1 on top of translate-then-extract (24.1 vs.\\ 14.1),",
    "The English-SFT adapter adds approximately \\RqFiveTunedExtractGain{} F1 on top of extract-then-translate (\\RqFiveTunedExtractAvg{}\nvs.\\ \\RqFiveBaseExtractAvg{}) and \\RqFiveTunedTranslateGain{} F1 on top of translate-then-extract (\\RqFiveTunedTranslateAvg{} vs.\\ \\RqFiveBaseTranslateAvg{}),",
    "RQ5 SFT gain over pipeline"
)

# ==== RQ6: key finding ====
sub(
    "The zh-SFT adapter raises Arabic F1 from 18.6 to 42.5, nearly matching the Arabic-trained\nadapter's own score of 41.8---despite zero vocabulary, morphology, or script overlap\nbetween Chinese and Arabic.\nMore strikingly, both adapters transfer to \\textit{completely unseen scripts}:\nar-SFT improves Hindi (Devanagari) by 14.8 points and Thai by 13.3 points;\nzh-SFT improves Hindi by 13.3 points and Thai by 27.4 points.",
    "The zh-SFT adapter raises Arabic F1 from \\RqSixEnSftAr{} to \\RqSixZhSftAr{}, nearly matching the Arabic-trained\nadapter's own score of \\RqSixArSftAr{}---despite zero vocabulary, morphology, or script overlap\nbetween Chinese and Arabic.\nMore strikingly, both adapters transfer to \\textit{completely unseen scripts}:\nar-SFT improves Hindi (Devanagari) by \\RqSixArSftHiGain{} points and Thai by \\RqSixArSftThGain{} points;\nzh-SFT improves Hindi by \\RqSixZhSftHiGain{} points and Thai by \\RqSixZhSftThGain{} points.",
    "RQ6 zh-SFT key finding"
)
sub(
    "Hindi supervision yields modest gains (hi-SFT $\\to$ ar: 23.1, $\\to$ zh: 26.6),",
    "Hindi supervision yields modest gains (hi-SFT $\\to$ ar: \\RqSixHiSftAr{}, $\\to$ zh: \\RqSixHiSftZh{}),",
    "RQ6 hi-SFT values"
)
sub(
    "Thai supervision is surprisingly strong: th-SFT $\\to$ ar = 45.1 is statistically\nindistinguishable from ar-SFT's own in-language score (41.8, $p=0.33$, 95\\% CI\non difference: [$-$3.0, 8.3]), and th-SFT $\\to$ hi = 52.0 is the highest off-diagonal\ntransfer to Hindi, 9.6 F1 above ar-SFT $\\to$ hi.",
    "Thai supervision is surprisingly strong: th-SFT $\\to$ ar = \\RqSixThSftAr{} is statistically\nindistinguishable from ar-SFT's own in-language score (\\RqSixArSftAr{}, $p=\\RqSixThVsArP{}$, 95\\% CI\non difference: [$-$\\RqSixThVsArCILo{}, \\RqSixThVsArCIHi{}]), and th-SFT $\\to$ hi = \\RqSixThSftHi{} is the highest off-diagonal\ntransfer to Hindi, \\RqSixThSftVsArSftHiGap{} F1 above ar-SFT $\\to$ hi.",
    "RQ6 th-SFT strong transfer"
)
sub(
    "Gemma-7B ar-SFT achieves 58.0/47.6/54.4/57.4 (ar/zh/hi/th), substantially above its\nown en-SFT baselines (30.7/28.6 for hi/th); Gemma zh-SFT reaches 56.3 on Thai from a\nChinese-only adapter.\nMistral-7B shows the same directional pattern at lower absolute scores (ar-SFT $\\to$ zh:\n32.8; zh-SFT $\\to$ th: 30.2),",
    "Gemma-7B ar-SFT achieves \\RqSixGemmaArSftAr{}/\\RqSixGemmaArSftZh{}/\\RqSixGemmaArSftHi{}/\\RqSixGemmaArSftTh{} (ar/zh/hi/th), substantially above its\nown en-SFT baselines (\\RqSixGemmaEnSftHi{}/\\RqSixGemmaEnSftTh{} for hi/th); Gemma zh-SFT reaches \\RqSixGemmaZhSftTh{} on Thai from a\nChinese-only adapter.\nMistral-7B shows the same directional pattern at lower absolute scores (ar-SFT $\\to$ zh:\n\\RqSixMistralArSftZh{}; zh-SFT $\\to$ th: \\RqSixMistralZhSftTh{}),",
    "RQ6 multi-model prose"
)
sub(
    "the Arabic adapter achieves\n41.8 F1 (vs.\\ 18.6 for English SFT) and the Chinese adapter achieves 57.6 (vs.\\ 33.5),\nnearly matching aya-expanse-8B (59.2) from 1,190 examples",
    "the Arabic adapter achieves\n\\RqSixArSftAr{} F1 (vs.\\ \\RqSixEnSftAr{} for English SFT) and the Chinese adapter achieves \\RqSixZhSftZh{} (vs.\\ \\RqSixEnSftZh{}),\nnearly matching aya-expanse-8B (\\RqTwoAyaZh{}) from 1,190 examples",
    "RQ6 in-language efficiency"
)
sub(
    "The residual gap is larger for Arabic (41.8 vs.\\ aya's 54.6),",
    "The residual gap is larger for Arabic (\\RqSixArSftAr{} vs.\\ aya's \\RqTwoAyaAr{}),",
    "RQ6 residual Arabic gap"
)
sub(
    "Applying extract-then-translate on top of the cross-lingual adapter further improves\nArabic (41.8 $\\to$ 50.3), closing more of the gap to aya.\nFor Chinese, the gain is marginal (57.6 $\\to$ 59.6),",
    "Applying extract-then-translate on top of the cross-lingual adapter further improves\nArabic (\\RqSixArSftAr{} $\\to$ \\RqSixArSftPlusExtractAr{}), closing more of the gap to aya.\nFor Chinese, the gain is marginal (\\RqSixZhSftZh{} $\\to$ \\RqSixZhSftPlusExtractZh{}),",
    "RQ6 combining SFT+translation"
)
sub(
    "from 46.9 / 51.8 F1 at 1,000 tokens (ar / zh) to 27.1 / 42.3 at 32,000 tokens.",
    "from \\RqSixArSftFineShortCtx{} / \\RqSixZhSftFineShortCtx{} F1 at 1,000 tokens (ar / zh) to \\RqSixArSftFineLongCtx{} / \\RqSixZhSftFineLongCtx{} at 32,000 tokens.",
    "RQ6 fine-grid depth"
)
sub(
    "bn-SFT\ntransfers above the en-SFT baseline on Hindi (34.5 vs.\\ 27.6) and Thai (32.2 vs.\\ 28.1),\nand ko-SFT similarly transfers (hi: 27.1, th: 29.2).",
    "bn-SFT\ntransfers above the en-SFT baseline on Hindi (\\RqSixBnSftHi{} vs.\\ \\RqSixEnSftHi{}) and Thai (\\RqSixBnSftTh{} vs.\\ \\RqSixEnSftTh{}),\nand ko-SFT similarly transfers (hi: \\RqSixKoSftHi{}, th: \\RqSixKoSftTh{}).",
    "RQ6 Bengali/Korean"
)
sub(
    "ar-SFT achieves 87.7 F1 on Arabic and 71--73 on Chinese, Hindi, and Thai;\nzh-SFT achieves 93.1 on Chinese and 63--73 on other languages.",
    "ar-SFT achieves \\RqSevenQaArSftAr{} F1 on Arabic and \\RqSevenQaArSftZh{}--\\RqSevenQaArSftTh{} on Chinese, Hindi, and Thai;\nzh-SFT achieves \\RqSevenQaZhSftZh{} on Chinese and \\RqSevenQaZhSftAr{}--\\RqSevenQaZhSftTh{} on other languages.",
    "RQ6 task generalization prose"
)

# ==== Discussion ====
sub(
    "Non-Latin adapters show higher QK share (0.38--0.39) than English SFT (0.34), confirming",
    "Non-Latin adapters show higher QK share (\\RqFourQkNonLatinMin{}--\\RqFourQkNonLatinMax{}) than English SFT (\\RqFourQkMeanEnSft{}), confirming",
    "discussion step 3 QK range"
)
sub(
    "All four non-Latin adapters show statistically identical QK share (0.378--0.385;\nall pairwise $p > 0.43$), so the weight-update mechanism does not differentiate them.\nThe best predictor is in-language adapter performance: off-diagonal transfer rank\ncorresponds perfectly with in-language F1 (Spearman $\\rho = 1.00$, exact $p = 0.083$,\n$n{=}4$;",
    "All four non-Latin adapters show statistically identical QK share (\\RqFourQkNonLatinMin{}--\\RqFourQkNonLatinMax{};\nall pairwise $p > 0.43$), so the weight-update mechanism does not differentiate them.\nThe best predictor is in-language adapter performance: off-diagonal transfer rank\ncorresponds perfectly with in-language F1 (Spearman $\\rho = \\RqSixSpearmanRho{}$, exact $p = \\RqSixSpearmanExactP{}$,\n$n{=}\\RqSixSpearmanN{}$;",
    "discussion step 4 QK + Spearman"
)
sub(
    "non-Latin scripts cluster at 0.46--1.40 tokens/char versus\nLatin/Cyrillic at 0.25--0.36 (Figure~\\ref{fig:tokenization}, left panel).",
    "non-Latin scripts cluster at \\RqDiscTokenDensityNonLatinMin{}--\\RqDiscTokenDensityNonLatinMax{} tokens/char versus\nLatin/Cyrillic at \\RqDiscTokenDensityLatinMin{}--\\RqDiscTokenDensityLatinMax{} (Figure~\\ref{fig:tokenization}, left panel).",
    "discussion tokenization density"
)
sub(
    "Target-language SFT (RQ6) outperforms translation alone for Chinese (57.6 vs.\\ 40.1)\nand is comparable for Arabic (41.8 vs.\\ 39.8).\nCombining target-language SFT with extract-then-translate yields the best results:\n50.3 on Arabic and 59.6 on Chinese, the latter matching aya-expanse-8B.\nThe residual Arabic gap (50.3 vs.\\ aya's 54.6)",
    "Target-language SFT (RQ6) outperforms translation alone for Chinese (\\RqSixZhSftZh{} vs.\\ \\RqFiveTunedExtractZh{})\nand is comparable for Arabic (\\RqSixArSftAr{} vs.\\ \\RqFiveTunedExtractAr{}).\nCombining target-language SFT with extract-then-translate yields the best results:\n\\RqSixArSftPlusExtractAr{} on Arabic and \\RqSixZhSftPlusExtractZh{} on Chinese, the latter matching aya-expanse-8B.\nThe residual Arabic gap (\\RqSixArSftPlusExtractAr{} vs.\\ aya's \\RqTwoAyaAr{})",
    "discussion mitigation strategies"
)

# ==== Conclusion ====
sub(
    "An adapter trained on Chinese matches an Arabic-trained adapter on Arabic retrieval\n(42.5 vs.\\ 41.8, $p=0.83$), and a Thai adapter is statistically indistinguishable\nfrom the Arabic adapter on Arabic (45.1 vs.\\ 41.8, $p=0.33$) while surpassing it by\n26.5 F1 points over English SFT ($p<0.01$).",
    "An adapter trained on Chinese matches an Arabic-trained adapter on Arabic retrieval\n(\\RqSixZhSftAr{} vs.\\ \\RqSixArSftAr{}, $p=\\RqSixZhVsArP{}$), and a Thai adapter is statistically indistinguishable\nfrom the Arabic adapter on Arabic (\\RqSixThSftAr{} vs.\\ \\RqSixArSftAr{}, $p=\\RqSixThVsArP{}$) while surpassing it by\n\\RqSixThSftArGainOverEn{} F1 points over English SFT ($p<0.01$).",
    "conclusion zh/th F1"
)
sub(
    "cross-script transfer breadth tracks in-language adapter\nquality (Spearman $\\rho=1.00$ across four adapters), not tokenization density ($r\\approx0$)\nnor update type (all four show identical QK share; all pairwise $p>0.43$).",
    "cross-script transfer breadth tracks in-language adapter\nquality (Spearman $\\rho=\\RqSixSpearmanRho{}$ across four adapters), not tokenization density ($r\\approx\\RqDiscDensityRNonLatin{}$)\nnor update type (all four show identical QK share; all pairwise $p>0.43$).",
    "conclusion Spearman + density r"
)

# ==== Appendix layerwise ====
sub(
    "Non-Latin-script adapters (ar, zh, hi, th) consistently show higher QK share (mean 0.38--0.39)\nthan the English adapter (0.34), peaking at layers 18--23.",
    "Non-Latin-script adapters (ar, zh, hi, th) consistently show higher QK share (mean \\RqFourQkNonLatinMin{}--\\RqFourQkNonLatinMax{})\nthan the English adapter (\\RqFourQkMeanEnSft{}), peaking at layers 18--23.",
    "appendix layerwise QK range"
)

# ==== Limitations ====
sub(
    "The tokenization-density gradient within non-Latin scripts does not predict transfer\non the full $n{=}16$ adapter $\\times$ test-language matrix ($r\\approx0.00$); the\noriginally reported $r{=}0.70$ was computed on only two adapters (ar-SFT, zh-SFT)\nand does not generalize.",
    "The tokenization-density gradient within non-Latin scripts does not predict transfer\non the full $n{=}16$ adapter $\\times$ test-language matrix ($r\\approx\\RqDiscDensityRNonLatin{}$); the\noriginally reported $r{=}\\RqDiscDensityROriginal{}$ was computed on only \\RqDiscDensityNOriginal{} adapters (ar-SFT, zh-SFT)\nand does not generalize.",
    "limitations tokenization density"
)
sub(
    "the exact two-tailed $p=0.083$\ndoes not reach conventional significance.",
    "the exact two-tailed $p=\\RqSixSpearmanExactP{}$\ndoes not reach conventional significance.",
    "limitations Spearman p"
)

# ==== Write ====
with open("latex/paper.tex", "w") as f:
    f.write(tex)

changed = sum(1 for a, b in zip(original.splitlines(), tex.splitlines()) if a != b)
print(f"\nDone. ~{changed} lines changed.")
