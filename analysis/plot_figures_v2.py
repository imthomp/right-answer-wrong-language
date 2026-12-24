"""Figures for paper v2. Reads metrics/v2_summary.json and metrics/v2_transfer_cells_llama.json,
both written by analysis/generate_macros_v2.py (run that first)."""

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
# V2_DATA/V2_FIG override for dev previews only
M = Path(os.environ.get("V2_DATA", ROOT / "metrics"))
FIG = Path(os.environ.get("V2_FIG", ROOT / "figures"))
FIG.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
LANGS = ["ar", "zh", "hi", "th", "de", "es"]
LANG_NAMES = {"ar": "Arabic", "zh": "Chinese", "hi": "Hindi", "th": "Thai", "de": "German", "es": "Spanish"}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})

summ = json.load(open(M / "v2_summary.json"))


def val(model, cond, lang, metric):
    return summ[f"{model}|{cond}"][lang][metric]


def style_axis(ax, ymax=100):
    ax.set_ylim(0, ymax)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xticks(range(len(LANGS)))
    ax.set_xticklabels([LANG_NAMES[l] for l in LANGS], rotation=30, ha="right")
    ax.axvline(3.5, color=MUTED, linewidth=0.6, linestyle=":")


def grouped_bars(ax, series, width):
    """series: list of (label, values, color, hatch)."""
    n = len(series)
    for i, (label, vals, color, hatch) in enumerate(series):
        xs = [x + (i - (n - 1) / 2) * width for x in range(len(LANGS))]
        ax.bar(xs, vals, width=width * 0.9, color=color, label=label, hatch=hatch,
               edgecolor="white", linewidth=0.6)


# Figure 1: standard vs script-aware F1, base and en-SFT (Llama)
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.4), sharey=True)
for ax, (cond, title) in zip(axes, [("base", "Llama-3.1-8B base"), ("en_sft", "Llama-3.1-8B + English SFT")]):
    grouped_bars(ax, [
        ("Standard F1", [val("llama", cond, l, "std") for l in LANGS], BLUE, None),
        ("Either-language F1", [val("llama", cond, l, "sa") for l in LANGS], ORANGE, "////"),
    ], width=0.38)
    style_axis(ax)
    ax.set_title(title, loc="left")
    ax.text(1.5, 95, "non-Latin", ha="center", color=MUTED, fontsize=7)
    ax.text(4.5, 95, "Latin", ha="center", color=MUTED, fontsize=7)
axes[0].set_ylabel("F1")
axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
fig.tight_layout()
fig.savefig(FIG / "v2_fig1_gap.pdf")
fig.savefig(FIG / "v2_fig1_gap.png", dpi=200)

# Figure 2: needle contribution (script-aware with needle minus needle absent)
fig, ax = plt.subplots(figsize=(3.3, 2.4))
series = []
for (cond, absent, label, color, hatch) in [
    ("base", "base_absent", "Base", BLUE, None),
    ("en_sft", "en_sft_absent", "English SFT", ORANGE, "////"),
    ("inst", "inst_absent", "Instruct", AQUA, "...."),
]:
    series.append((label, [val("llama", cond, l, "sa") - val("llama", absent, l, "sa") for l in LANGS],
                   color, hatch))
grouped_bars(ax, series, width=0.27)
style_axis(ax, ymax=80)
ax.set_ylabel("Needle contribution (F1)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=3,
          handlelength=1.2, columnspacing=1.0)
fig.tight_layout()
fig.savefig(FIG / "v2_fig2_contribution.pdf")
fig.savefig(FIG / "v2_fig2_contribution.png", dpi=200)

# Figure 3: transfer gain vs drop in English output (Llama off-diagonal cells)
cells = json.load(open(M / "v2_transfer_cells_llama.json"))
groups = {"non-Latin SFT (ar/zh/hi/th)": (BLUE, "o"), "German SFT": (ORANGE, "s"),
          "Matched English SFT": (AQUA, "^")}
fig, ax = plt.subplots(figsize=(3.3, 2.5))
for (adapter, _lang), x, y in zip(cells["cells"], cells["x_eng_drop_pts"], cells["y_std_gain"]):
    g = ("German SFT" if adapter == "de_sft" else
         "Matched English SFT" if adapter == "en_matched" else "non-Latin SFT (ar/zh/hi/th)")
    color, marker = groups[g]
    ax.scatter(x, y, s=34, color=color, marker=marker, edgecolor="white", linewidth=0.8, zorder=3)
for g, (color, marker) in groups.items():
    ax.scatter([], [], s=34, color=color, marker=marker, label=g)
ax.axhline(0, color=MUTED, linewidth=0.6)
ax.axvline(0, color=MUTED, linewidth=0.6)
ax.grid(True, color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
ax.set_xlabel("Drop in English answers vs. en-SFT (pts)")
ax.set_ylabel("Standard-F1 gain vs. en-SFT")
ax.legend(loc="upper left", frameon=False, fontsize=6.5)
fig.tight_layout()
fig.savefig(FIG / "v2_fig3_transfer.pdf")
fig.savefig(FIG / "v2_fig3_transfer.png", dpi=200)
print("Wrote figures/v2_fig{1,2,3}_*.{pdf,png}")

# Figure 1 (column width, short paper): en-SFT only
fig, ax = plt.subplots(figsize=(3.3, 2.3))
grouped_bars(ax, [
    ("Standard F1", [val("llama", "en_sft", l, "std") for l in LANGS], BLUE, None),
    ("Either-language F1", [val("llama", "en_sft", l, "sa") for l in LANGS], ORANGE, "////"),
], width=0.38)
style_axis(ax)
ax.set_ylabel("F1")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=2, handlelength=1.2)
ax.text(1.5, 93, "non-Latin", ha="center", color=MUTED, fontsize=7)
ax.text(4.5, 93, "Latin", ha="center", color=MUTED, fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "v2_fig1_gap_col.pdf")
fig.savefig(FIG / "v2_fig1_gap_col.png", dpi=200)
print("Wrote figures/v2_fig1_gap_col.{pdf,png}")
