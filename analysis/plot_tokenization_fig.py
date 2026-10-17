"""Regenerate fig10 with the corrected 3-panel analysis.

Panel 1: LLaMA tokenization density by language (as before).
Panel 2: Training-language density vs. transfer F1, full n=16 non-Latin matrix (r≈0.00).
Panel 3: Avg off-diagonal F1 grouped by word-boundary property (zh/th vs ar/hi).

Loads pre-computed densities from metrics/tokenization_density.json — no tokenizer needed.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

DENSITY = json.load(open("metrics/tokenization_density.json"))

# Full 5×4 transfer matrix (includes hi-SFT and th-SFT)
MATRIX = {
    "ar":  {"ar": 41.8, "zh": 44.3, "hi": 42.4, "th": 41.4},
    "zh":  {"ar": 42.5, "zh": 57.6, "hi": 40.9, "th": 55.5},
    "hi":  {"ar": 23.1, "zh": 26.6, "hi": 35.3, "th": 31.6},
    "th":  {"ar": 45.1, "zh": 48.5, "hi": 52.0, "th": 63.4},
}
EN_BASELINE = {"ar": 18.6, "zh": 33.5, "hi": 27.6, "th": 28.1}

NON_LATIN = ["ar", "zh", "hi", "th"]

SCRIPT_FAMILY = {
    "en": "Latin", "de": "Latin", "es": "Latin",
    "ru": "Cyrillic",
    "ar": "Non-Latin", "zh": "Non-Latin", "hi": "Non-Latin",
    "th": "Non-Latin", "bn": "Non-Latin", "ko": "Non-Latin",
}
FAMILY_COLORS = {
    "Latin":    "#9e9e9e",
    "Cyrillic": "#2a78d6",
    "Non-Latin": "#eda100",
}


def main():
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2), dpi=200)

    # ----------------------------------------------------------------
    # Panel 1: density bar chart
    # ----------------------------------------------------------------
    ax = axes[0]
    langs_sorted = sorted(DENSITY, key=DENSITY.get, reverse=True)
    colors_bar = [FAMILY_COLORS.get(SCRIPT_FAMILY.get(l, "Non-Latin"), "#eda100")
                  for l in langs_sorted]
    ax.barh(langs_sorted, [DENSITY[l] for l in langs_sorted], color=colors_bar, height=0.6)
    ax.set_xlabel("Token density (tokens / non-space char)", fontsize=9)
    ax.set_title("LLaMA-3.1-8B tokenization\nby language", fontsize=10)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)

    non_lat = [DENSITY[l] for l in DENSITY if SCRIPT_FAMILY.get(l) == "Non-Latin"]
    lat     = [DENSITY[l] for l in DENSITY if SCRIPT_FAMILY.get(l) != "Non-Latin"]
    if min(non_lat) > max(lat):
        bnd = (max(lat) + min(non_lat)) / 2
        ax.axvline(bnd, color="#cccccc", linewidth=1.0, linestyle="--")

    from matplotlib.patches import Patch
    legend_elems = [Patch(facecolor=c, label=f) for f, c in FAMILY_COLORS.items()]
    ax.legend(handles=legend_elems, fontsize=7, frameon=False, loc="lower right")

    # ----------------------------------------------------------------
    # Panel 2: density scatter on full n=16 non-Latin matrix (null result)
    # ----------------------------------------------------------------
    ax2 = axes[1]
    xs, ys, labels = [], [], []
    for tr in NON_LATIN:
        for te in NON_LATIN:
            xs.append(DENSITY[tr])
            ys.append(MATRIX[tr][te] - EN_BASELINE[te])
            labels.append(f"{tr}→{te}")

    xs, ys = np.array(xs), np.array(ys)
    r, pval = stats.pearsonr(xs, ys)
    m, b, *_ = stats.linregress(xs, ys)
    x_line = np.linspace(min(xs) - 0.05, max(xs) + 0.05, 100)
    ax2.plot(x_line, m * x_line + b, color="#cccccc", linewidth=1.2, zorder=0)
    ax2.text(0.97, 0.97, f"r = {r:.2f}  (p = {pval:.2f})",
             transform=ax2.transAxes, ha="right", va="top",
             fontsize=8, color="#555555")

    # Color points by training adapter (each group of 4 same x-value)
    adapter_colors = {"ar": "#c1392b", "zh": "#2980b9", "hi": "#27ae60", "th": "#8e44ad"}
    for x, y, lbl in zip(xs, ys, labels):
        tr = lbl.split("→")[0]
        matched = lbl.split("→")[0] == lbl.split("→")[1]
        ax2.scatter(x, y, color=adapter_colors[tr], s=55, zorder=2,
                    edgecolors="white" if matched else "none", linewidths=1.2)
        ax2.annotate(lbl, (x, y), fontsize=6.5, xytext=(3, 2),
                     textcoords="offset points", color="#444444")

    ax2.set_xlabel("Training language density (tokens/char)", fontsize=9)
    ax2.set_ylabel("F1 gain over en-SFT", fontsize=9)
    ax2.set_title(r"Density vs. transfer gain" + "\n" + r"(full $n=16$ non-Latin matrix)", fontsize=10)
    ax2.tick_params(labelsize=8)
    ax2.spines[["top", "right"]].set_visible(False)

    # Legend for colors
    for tr, c in adapter_colors.items():
        ax2.scatter([], [], color=c, s=40, label=f"{tr}-SFT")
    ax2.legend(fontsize=7, frameon=False, loc="upper left")

    # ----------------------------------------------------------------
    # Panel 3: in-language F1 vs avg off-diagonal F1 (Spearman rho=1.00)
    # ----------------------------------------------------------------
    ax3 = axes[2]

    in_lang  = {"ar": 41.8, "zh": 57.6, "hi": 35.3, "th": 63.4}

    def avg_off_diagonal(adapter):
        return np.mean([MATRIX[adapter][te] for te in NON_LATIN if te != adapter])

    off_diag = {a: avg_off_diagonal(a) for a in NON_LATIN}

    xs3 = np.array([in_lang[a]  for a in NON_LATIN])
    ys3 = np.array([off_diag[a] for a in NON_LATIN])

    # Fit line
    from scipy import stats as _stats
    m, b, *_ = _stats.linregress(xs3, ys3)
    x_line = np.linspace(min(xs3) - 3, max(xs3) + 3, 100)
    ax3.plot(x_line, m * x_line + b, color="#cccccc", linewidth=1.2, zorder=0)

    for a in NON_LATIN:
        ax3.scatter(in_lang[a], off_diag[a], color=adapter_colors[a],
                    s=80, zorder=2, edgecolors="white", linewidths=0.8)
        ax3.annotate(f"{a}-SFT", (in_lang[a], off_diag[a]),
                     fontsize=8, xytext=(5, 3), textcoords="offset points")

    ax3.text(0.05, 0.95,
             r"Spearman $\rho=1.00$" + "\n" + r"exact $p=0.083$  ($n=4$)",
             transform=ax3.transAxes, ha="left", va="top",
             fontsize=8, color="#555555")
    ax3.set_xlabel("In-language F1", fontsize=9)
    ax3.set_ylabel("Avg off-diagonal F1", fontsize=9)
    ax3.set_title("Adapter quality predicts\ncross-script transfer", fontsize=10)
    ax3.tick_params(labelsize=8)
    ax3.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    out = "figures/fig10_tokenization.png"
    os.makedirs("figures", exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved -> {out}")

    print(f"\nPanel 2: density vs. gain, n=16, r={r:.3f}, p={pval:.3f}")
    print("\nPanel 3: in-language vs off-diagonal")
    for a in NON_LATIN:
        print(f"  {a}-SFT: in-lang={in_lang[a]:.1f}  off-diag={off_diag[a]:.1f}  "
              f"density={DENSITY[a]:.3f}")


if __name__ == "__main__":
    main()
