"""Data efficiency curve: F1 vs number of training examples for ar-SFT."""

import json, os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LANG_COLORS = {"ar": "#c1392b", "zh": "#2980b9", "hi": "#27ae60", "th": "#8e44ad"}

def parse_results(fname):
    d = json.load(open(fname))
    results = d.get("results", [])
    per_lang = {}
    if isinstance(results, list):
        for r in results:
            lang = r.get("lang")
            f1 = r.get("F1 Score")
            if lang and f1 is not None:
                per_lang.setdefault(lang, []).append(f1)
        return {l: np.mean(v) for l, v in per_lang.items()}
    return {}

def main():
    # Fixed data sizes and paths
    points = {}
    for n, fname in [
        (100, "metrics/Llama-3.1-8B_xling_sft_ar_n100_eval_phaseJ.json"),
        (300, "metrics/Llama-3.1-8B_xling_sft_ar_n300_eval_phaseJ.json"),
        (600, "metrics/Llama-3.1-8B_xling_sft_ar_n600_eval_phaseJ.json"),
    ]:
        points[n] = parse_results(fname)

    # Full ar-SFT from Phase F/G/H (compiled from multiple evals)
    full = {
        "ar": 41.8, "zh": 44.3, "hi": 42.4, "th": 41.4,
    }
    points[1190] = full

    # en-SFT baselines
    en_baseline = {"ar": 18.6, "zh": 33.5, "hi": 27.6, "th": 28.1}

    fig, ax = plt.subplots(figsize=(5.5, 3.8), dpi=200)

    for lang, color in LANG_COLORS.items():
        xs = sorted(points.keys())
        ys = [points[n].get(lang, np.nan) for n in xs]
        ax.plot(xs, ys, "o-", color=color, label=lang, linewidth=1.8, markersize=5)
        # Dashed horizontal baseline
        ax.axhline(en_baseline[lang], color=color, linewidth=0.8, linestyle="--", alpha=0.5)

    ax.set_xlabel("Training examples (ar-SFT)", fontsize=9)
    ax.set_ylabel("Avg F1 (factual, coarse grid)", fontsize=9)
    ax.set_title("Data efficiency: ar-SFT on non-Latin scripts", fontsize=10)
    ax.set_xscale("log")
    ax.set_xticks([100, 300, 600, 1190])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8, frameon=False, title="Test lang", title_fontsize=8)
    ax.text(0.98, 0.05,
            "Dashed = en-SFT baseline per language",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7, color="#888888")
    ax.spines[["top", "right"]].set_visible(False)

    out = "figures/fig11_data_efficiency.png"
    os.makedirs("figures", exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved -> {out}")

    print("\nData points:")
    for n in sorted(points.keys()):
        print(f"  n={n}: {points[n]}")

if __name__ == "__main__":
    main()
