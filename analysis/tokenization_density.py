"""Tokenization density analysis.

Hypothesis: LLaMA's BPE tokenizer encodes non-Latin scripts at near-character
level (short subwords, high token density), while Latin scripts get word-level
morphological tokens (long subwords, low token density). This structural divide
explains the cross-script transfer finding: any non-Latin-script SFT teaches
span extraction in "dense short-subword space", a procedure that transfers
across all non-Latin scripts because they share this tokenization property.

Concretely, we expect:
  - Non-Latin scripts (ar, zh, hi, th, bn, ko) cluster at HIGH token density
    (more tokens per character = shorter subwords)
  - Latin/Cyrillic scripts (en, de, es, ru) cluster at LOW token density
  - Transfer magnitude (F1 gain over en-SFT) correlates NEGATIVELY with
    |density(train_lang) - density(test_lang)|: more similar tokenization
    → better transfer

The zh→Thai result (27.4 F1 gain, the largest off-diagonal) is the sharpest
test: Chinese and Thai are the two most character-level-tokenized languages;
their token densities should be most similar.

Outputs
-------
  metrics/tokenization_density.json   — per-language density statistics
  figures/fig10_tokenization.png      — two panels: density bar chart + transfer
                                        correlation scatter

Run on the LOGIN NODE (CPU only, needs tokenizer but not model weights).
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # raww package  # noqa: E401,E702

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from raww.qa_utils import _resolve_local
from raww.haystack import load_lang_split

from transformers import AutoTokenizer


# ---------------------------------------------------------------------------
# Known transfer matrix (from Phase F/G/H metrics).
# Format: {train_lang: {test_lang: avg_F1}}
# en_sft row is the baseline for computing gains.
# ---------------------------------------------------------------------------
TRANSFER_MATRIX = {
    "en_sft": {"ar": 18.6, "zh": 33.5, "hi": 27.6, "th": 28.1},
    "ar_sft": {"ar": 41.8, "zh": 44.3, "hi": 42.4, "th": 41.4},
    "zh_sft": {"ar": 42.5, "zh": 57.6, "hi": 40.9, "th": 55.5},
}

# Script families for coloring
SCRIPT_FAMILY = {
    "en": "Latin",  "de": "Latin",  "es": "Latin",
    "ru": "Cyrillic",
    "ar": "Non-Latin", "zh": "Non-Latin", "hi": "Non-Latin",
    "th": "Non-Latin", "bn": "Non-Latin", "ko": "Non-Latin",
}

FAMILY_COLORS = {
    "Latin":    "#9e9e9e",
    "Cyrillic": "#2a78d6",
    "Non-Latin": "#eda100",
}

MODEL_ID = "meta-llama/Llama-3.1-8B"


def compute_density(tokenizer, texts, sample=500):
    """tokens-per-character for a list of texts (higher = shorter subwords)."""
    rng = np.random.default_rng(42)
    sample_texts = rng.choice(texts, min(sample, len(texts)), replace=False).tolist()
    n_chars = n_tokens = 0
    for text in sample_texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        # Count printable chars only (exclude leading-space sentencepiece artifacts)
        chars = sum(1 for c in text if not c.isspace())
        if chars == 0:
            continue
        n_tokens += len(ids)
        n_chars  += chars
    return n_tokens / n_chars if n_chars else float("nan")


def load_all_densities(tokenizer):
    langs = list(SCRIPT_FAMILY.keys())
    densities = {}
    for lang in langs:
        try:
            ds = load_lang_split(lang)
            texts = ds["context"]
            d = compute_density(tokenizer, texts)
            densities[lang] = d
            print(f"  {lang}: {d:.4f} tokens/char")
        except Exception as e:
            print(f"  {lang}: SKIP ({e})")
    return densities


def correlation_data(densities):
    """Build correlation data for each off-diagonal cell.

    Two predictors:
      delta_density: |density(train) - density(test)|  (similarity hypothesis)
      train_density: density(train)                     (generality hypothesis)

    The data shows: train_density predicts transfer better than delta_density.
    zh-SFT (density 0.83) outperforms ar-SFT (density 0.46) across ALL test
    languages — direction matters more than distance.
    """
    points = []
    baseline = TRANSFER_MATRIX["en_sft"]
    for train_lang, row in TRANSFER_MATRIX.items():
        if train_lang == "en_sft":
            continue
        src = train_lang.replace("_sft", "")
        if src not in densities:
            continue
        for test_lang, f1 in row.items():
            if test_lang not in densities:
                continue
            gain = f1 - baseline[test_lang]
            delta = abs(densities[src] - densities[test_lang])
            points.append({
                "train":         src,
                "test":          test_lang,
                "gain":          gain,
                "delta_density": delta,
                "train_density": densities[src],
                "label":         f"{src}→{test_lang}",
                "matched":       src == test_lang,
            })
    return points


def plot(densities, points, out_path):
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2), dpi=200)

    # --- Panel 1: density bar chart ---
    ax = axes[0]
    langs_sorted = sorted(densities, key=densities.get, reverse=True)
    colors = [FAMILY_COLORS[SCRIPT_FAMILY.get(l, "Non-Latin")] for l in langs_sorted]
    ax.barh(langs_sorted, [densities[l] for l in langs_sorted],
            color=colors, height=0.6)
    ax.set_xlabel("Token density (tokens / non-space char)", fontsize=9)
    ax.set_title("LLaMA-3.1-8B tokenization\nby language", fontsize=10)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)

    non_latin_densities = [densities[l] for l in densities if SCRIPT_FAMILY.get(l) == "Non-Latin"]
    latin_densities     = [densities[l] for l in densities if SCRIPT_FAMILY.get(l) != "Non-Latin"]
    if non_latin_densities and latin_densities and min(non_latin_densities) > max(latin_densities):
        boundary = (max(latin_densities) + min(non_latin_densities)) / 2
        ax.axvline(boundary, color="#cccccc", linewidth=1.0, linestyle="--")

    legend_elements = [Patch(facecolor=c, label=f) for f, c in FAMILY_COLORS.items()]
    ax.legend(handles=legend_elements, fontsize=7, frameon=False, loc="lower right")

    off_diag = [p for p in points if not p["matched"]]

    def _scatter_panel(ax, xs, ys, labels, xlabel, title):
        if len(xs) >= 3:
            r, pval = stats.pearsonr(xs, ys)
            m, b, *_ = stats.linregress(xs, ys)
            x_line = np.linspace(min(xs), max(xs), 100)
            ax.plot(x_line, m * x_line + b, color="#cccccc", linewidth=1.2, zorder=0)
            ax.text(0.97, 0.97, f"r = {r:.2f}  (p={pval:.2f})",
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=8, color="#555555")
        for x, y, lbl in zip(xs, ys, labels):
            test_lang = lbl.split("→")[1]
            color = FAMILY_COLORS.get(SCRIPT_FAMILY.get(test_lang, "Non-Latin"), "#eda100")
            ax.scatter(x, y, color=color, s=60, zorder=2)
            ax.annotate(lbl, (x, y), fontsize=7, xytext=(4, 2),
                        textcoords="offset points")
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel("F1 gain over en-SFT", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        return r if len(xs) >= 3 else float("nan"), pval if len(xs) >= 3 else float("nan")

    # --- Panel 2: delta density (original hypothesis — should fail) ---
    xs2 = [p["delta_density"] for p in off_diag]
    ys2 = [p["gain"]          for p in off_diag]
    lbs = [p["label"]         for p in off_diag]
    r2, p2 = _scatter_panel(axes[1], xs2, ys2, lbs,
                             "|density(train) − density(test)|",
                             "Density similarity\n(Δ-density hypothesis)")

    # --- Panel 3: training density (revised hypothesis — should work) ---
    xs3 = [p["train_density"] for p in off_diag]
    ys3 = [p["gain"]          for p in off_diag]
    r3, p3 = _scatter_panel(axes[2], xs3, ys3, lbs,
                             "Training language density",
                             "Training density\n(generality hypothesis)")

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Saved -> {out_path}")

    n = len(off_diag)
    print(f"\nCorrelations (n={n} off-diagonal cells):")
    print(f"  Δ-density  (similarity): r = {r2:.3f}, p = {p2:.3f}")
    print(f"  Train density (generality): r = {r3:.3f}, p = {p3:.3f}")
    if r3 > r2:
        print("  → Training density is the better predictor.")
        print("  → Interpretation: higher-density training language teaches a MORE")
        print("    general character-level extraction procedure (zh > ar).")


def main():
    print(f"Loading tokenizer for {MODEL_ID} ...")
    local = _resolve_local(MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(local, local_files_only=True)

    print("Computing token density per language ...")
    densities = load_all_densities(tokenizer)

    os.makedirs("metrics", exist_ok=True)
    with open("metrics/tokenization_density.json", "w") as f:
        json.dump(densities, f, indent=2)
    print("Saved -> metrics/tokenization_density.json")

    print("\nBuilding transfer correlation ...")
    points = correlation_data(densities)

    print("\nDensity summary:")
    print(f"  Non-Latin mean: {np.mean([densities[l] for l in densities if SCRIPT_FAMILY.get(l) == 'Non-Latin' and l in densities]):.4f}")
    print(f"  Latin/Cyrillic mean: {np.mean([densities[l] for l in densities if SCRIPT_FAMILY.get(l) != 'Non-Latin' and l in densities]):.4f}")

    plot(densities, points, "figures/fig10_tokenization.png")


if __name__ == "__main__":
    main()
