"""Generate fig7: full 5×4 bidirectional transfer matrix as a heatmap + grouped bars."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# Hardcoded from paper results (en-SFT from PhaseB, others from Phase F/G/H/I)
MATRIX = {
    "en-SFT": {"ar": 18.6, "zh": 33.5, "hi": 27.6, "th": 28.1},
    "ar-SFT": {"ar": 41.8, "zh": 44.3, "hi": 42.4, "th": 41.4},
    "zh-SFT": {"ar": 42.5, "zh": 57.6, "hi": 40.9, "th": 55.5},
    "hi-SFT": {"ar": 23.1, "zh": 26.6, "hi": 35.3, "th": 31.6},
    "th-SFT": {"ar": 45.1, "zh": 48.5, "hi": 52.0, "th": 63.4},
}

ADAPTERS = ["en-SFT", "ar-SFT", "zh-SFT", "hi-SFT", "th-SFT"]
LANGS    = ["ar", "zh", "hi", "th"]

def main():
    data = np.array([[MATRIX[a][l] for l in LANGS] for a in ADAPTERS])

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=200,
                             gridspec_kw={"width_ratios": [1, 1.5]})

    # --- Panel 1: heatmap ---
    ax = axes[0]
    vmin, vmax = 15, 65
    cmap = plt.cm.YlOrRd
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(LANGS)))
    ax.set_xticklabels(LANGS, fontsize=9)
    ax.set_yticks(range(len(ADAPTERS)))
    ax.set_yticklabels(ADAPTERS, fontsize=9)
    ax.set_xlabel("Test language", fontsize=9)
    ax.set_ylabel("Training adapter", fontsize=9)
    ax.set_title("Transfer matrix (avg F1)", fontsize=10)

    for i, adapter in enumerate(ADAPTERS):
        for j, lang in enumerate(LANGS):
            val = data[i, j]
            # Diagonal (matched) gets a box outline
            matched = (adapter.replace("-SFT","").lower() == lang)
            color = "white" if val > 45 else "black"
            text = ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                           fontsize=8, color=color,
                           fontweight="bold" if matched else "normal")
            if matched:
                rect = plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                     fill=False, edgecolor="white",
                                     linewidth=2.0)
                ax.add_patch(rect)

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="avg F1")

    # --- Panel 2: grouped bar chart (all adapters on all test langs) ---
    ax2 = axes[1]
    x = np.arange(len(LANGS))
    width = 0.15
    colors = ["#888888", "#c1392b", "#2980b9", "#27ae60", "#8e44ad"]
    offsets = np.linspace(-2, 2, len(ADAPTERS)) * width

    for i, (adapter, color) in enumerate(zip(ADAPTERS, colors)):
        vals = [MATRIX[adapter][l] for l in LANGS]
        bars = ax2.bar(x + offsets[i], vals, width, label=adapter,
                       color=color, alpha=0.88)

    ax2.set_xticks(x)
    ax2.set_xticklabels(LANGS, fontsize=9)
    ax2.set_ylabel("Avg F1 (factual, coarse grid)", fontsize=9)
    ax2.set_title("Script-general transfer by adapter", fontsize=10)
    ax2.legend(fontsize=7.5, frameon=False, ncol=2)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.tick_params(labelsize=8)
    ax2.set_ylim(0, 70)
    ax2.axhline(0, color="black", linewidth=0.5)

    fig.tight_layout()
    out = "figures/fig7_transfer_matrix.png"
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved -> {out}")

if __name__ == "__main__":
    main()
