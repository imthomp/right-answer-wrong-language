"""Flag numeric literals in the paper (default latex/main.tex) that are not generated macros.

Every data-derived number must come from latex/macros_v2.tex. Numbers that are design
parameters or names (grid sizes, LoRA rank, model sizes, years) are allowed only if listed in
ALLOWED with a reason. Exit code 1 if anything unexplained remains.
"""

import re
import sys
from pathlib import Path

TEX = Path(__file__).resolve().parent.parent / "latex" / (sys.argv[1] if len(sys.argv) > 1 else "main.tex")

# literal (as it appears in context) -> reason it is not a data claim
ALLOWED = {
    "(seed-42)": "training seed",
    "95\\% intervals": "CI level", "seed-42 residual": "random seed label",
    "Qwen2.5-72B-Instruct": "model name", "Qwen-2.5-14B": "model name", "Qwen2.5-32B": "model name", "Qwen2.5-72B": "model name", "(14B:": "model size label",
    "42 (held-out single seed; original Llama 42/1/2)": "training seeds",
    "97.5\\% of": "quantile definition (2.5th percentile)", "EL F1 $\\geq$ 0.5": "closed-book threshold (design)",
    "google/gemma-7b": "checkpoint id", "mistralai/Mistral-7B-v0.1": "checkpoint id", "float16": "dtype",
    "facebook/nllb-200-distilled-600M": "checkpoint id",
    "72B": "model size", "all 49 language pairs": "dataset structure (MLQA language pairs)",
    "\\alpha=0.05": "significance level", "2.5th percentile": "reported quantile",
    "42 (range over 42/1/2)": "training seeds", "42; Llama 42/1/2": "training seeds",
    "transformers 4.57.3": "library version", "PEFT 0.18.0": "library version", "TRL 0.25.1": "library version",
    "transformers 5.2": "library version", "TRL 0.28": "library version", "beyond 2k tokens": "grid design",
    "transformers 4 (": "library major version", "transformers 5.2.0": "library version", "PEFT 0.18.1": "library version", "TRL 0.28.0": "library version",
    "Mistral-v0.3": "model name", "Gemma-2": "model name", "DeepSeek-V2-Lite": "model name", "Qwen-2.5": "model name",
    "1.5B to 72B": "model size range (their Qwen series)", "7B:": "model size", "Qwen-2.5-72B-Instruct": "model name",
    "qwem-2.5-instruct": "string in their code", "test\\_xquad\\_v1.py": "file name", "test\\_xquad\\_v2.py": "file name",
    "at most 256 new tokens": "decoding setting of their code",
    "the 1.5B model": "model size", "seeds 1 and 2": "training seeds (design)",
    "Llama-3.1-8B": "model name", "Qwen3-235B-A22B-Instruct-2507": "model name", "Qwen3-235B-A22B": "model name", "Llama-3.3-70B-Instruct": "model name", "Llama-3.1-8B-Instruct": "model name", "Gemma-7B": "model name",
    "Mistral-7B": "model name", "NLLB-200": "model name", "Qwen2.5-32B-Instruct": "model name", "Llama-3-70B": "model name", "Gemma-2-9B": "model name", "32B": "model size", "70B": "model size", "8B": "model size", "Llama-3.1": "model name", "Qwen2.5-7B": "model name", "Llama~3": "model name", "Llama-3.1-8B-Inst.": "model name", "Qwen2.5-7B-Inst.": "model name", "Qwen3-8B": "model name", "Qwen3": "model name", "Gemma-2-9B-it": "model name", "Mistral-7B-Inst.-v0.3": "model name", "Aya-Expanse-8B": "model name", "7--9B": "model sizes", "bf16": "precision setting", "7--8B": "model sizes", "4-bit": "quantization setting",
    "NF4": "quantization setting", "2k": "grid design", "4k": "grid design", "8k": "grid design",
    "8k-token": "grid design", "at 0\\%, 50\\%": "grid design (depths)", "or 100\\% depth": "grid design (depths)",
    "80\\%": "metric definition (ASCII threshold)", "below 100": "metric definition (max F1)",
    "$\\geq$ 50": "metric definition (F1 >= 50 threshold)", "at least 50": "metric definition (F1 >= 50 threshold)",
    "32 layers": "number of layers (architecture)",
    "rank 16": "hyperparameter", "\\alpha=32": "hyperparameter", "2\\times10^{-4}": "hyperparameter",
    "3 epochs": "hyperparameter", "batch size 2": "hyperparameter", "4 gradient": "hyperparameter",
    "50 new tokens": "decoding setting",
"CC BY-SA 4.0": "license version", "95\\% CI": "CI level", "95\\% item-bootstrap": "CI level", "BLOOMZ-7B1": "model name", "Aya-23-8B": "model name", "Aya-23": "model name", "Aya-101": "model name", "95\\% confidence": "CI level", "95\\% paragraph-bootstrap": "CI level", "95\\% bootstrap": "CI level", "at 0.05": "significance level", "MPEG-2": "example name (format standard)", "seed 42": "random seed", "dropout 0": "hyperparameter", "PEFT 0.18": "library version", "lm-evaluation-harness 0.4.13": "software version", "NLLB-600M": "model name", "4.0, because": "library version (datasets)", "all\n49 MLQA": "dataset structure (language pairs)", "49 MLQA": "dataset structure (language pairs)", "above 100": "definition (share over 100% = SA gap reverses)",
    "to seven languages with MLQA": "MLNeedle language count (cited)",
    "1--4 scale": "human-label scale (design)", "4~$\\to$~1, 3~$\\to$~0.5, 1--2~$\\to$~0, is at least 0.5": "pre-registered label rule (design)",
    "with 3 as half, is at least 0.5": "pre-registered label rule (design)", "at 0.5 or more": "accept threshold (design)",
    "only a 4\ncounts": "human-label scale point (design)", "only a 4 counts": "human-label scale point (design)",
    "reach F1 0.5": "accept threshold (design)", "150 characters": "length cap tested (design; human_model_level.length_caps)",
    "/\\MlCapOneFiftyRec{}, 100": "length cap tested (design)", "/\\MlCapHundredRec{}, 60": "length cap tested (design)", "when only a 4": "human-label scale point (design)", "raised to 1 when": "score definition (binary credit)",
    "/\\MlCapSixtyRec{}, 40": "length cap tested (design)",
    "H1 from": "hypothesis label", "aspredicted.org/zt6z5t": "preregistration URL", "only a 4 as correct": "human-label scale point (design)", "H2 from": "hypothesis label", "H3 from": "hypothesis label",
}

ANCHORS = [re.escape(k) for k in sorted(ALLOWED, key=len, reverse=True)]


def strip(text):
    text = re.sub(r"(?<!\\)%.*", "", text)                                  # comments
    text = re.sub(r"\b(F1|v1|v2)\b|_v2", " ", text)                             # metric / file names
    text = re.sub(r"\\(multicolumn|setlength\\itemsep|setlength\{\\tabcolsep\}|setlength\{\\itemsep\}|addtocounter\{table\})\{-?\d+(\.\d+)?(pt)?\}", " ", text)
    text = re.sub(r"\\(begin|end)\{[^}]*\}(\[[^\]]*\])?(\{[^}]*\})?", " ", text)
    text = re.sub(r"\\(ref|label|cite[pt]?|citep|citet|input|includegraphics|bibliography|usepackage"
                  r"|newfontfamily|documentclass)(\[[^\]]*\])?\{[^}]*\}", " ", text)
    text = re.sub(r"\[(width|Script|Language)[^\]]*\]", " ", text)
    text = re.sub(r"p\{\d+(\.\d+)?cm\}", " ", text)                     # tabular column widths
    text = re.sub(r"\\[A-Za-z]+", " ", text)                                # macro names (no digits)
    return text


def strip_pending(text):
    """Drop \\PENDING{...} placeholders (balanced braces); they are reported separately."""
    out, i = [], 0
    while (j := text.find("\\PENDING{", i)) != -1:
        out.append(text[i:j])
        depth, k = 0, j + len("\\PENDING")
        while True:
            depth += {"{": 1, "}": -1}.get(text[k], 0)
            k += 1
            if depth == 0:
                break
        out.append(" " + "\n" * text[j:k].count("\n"))
        i = k
    return "".join(out) + text[i:]


def main():
    raw = TEX.read_text()
    n_pending = raw.split("\\begin{document}", 1)[1].count("\\PENDING{")
    raw = strip_pending(raw)
    body = raw.split("\\begin{document}", 1)[1]
    flagged = []
    for lineno, line in enumerate(body.splitlines(), raw.split("\\begin{document}")[0].count("\n") + 2):
        s = re.sub(r"(?<!\\)%.*", "", line)
        for anchor in ANCHORS:
            s = re.sub(anchor, " ", s)
        s = strip(s)
        for m in re.finditer(r"\d+(?:\.\d+)?", s):
            flagged.append((lineno, m.group(), line.strip()[:110]))
    for lineno, num, ctx in flagged:
        print(f"{TEX.name}:{lineno}: '{num}'  | {ctx}")
    print(f"\n{len(flagged)} unexplained numeric literal(s)")
    if n_pending:
        print(f"WARNING: {n_pending} \\PENDING placeholder(s) in the paper; resolve before submission")
    sys.exit(1 if flagged else 0)


if __name__ == "__main__":
    main()
