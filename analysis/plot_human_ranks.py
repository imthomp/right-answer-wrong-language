"""Model-level validation figure: each harness model's rank by human-judged accuracy (x) against its rank by span F1
and by content credit (y), on the 120 human-evaluation items. Reads metrics/human_model_level.json (from
analysis/human_model_level.py). Writes figures/v2_fig_human_ranks.pdf (and .png).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BLUE, ORANGE, GRAY, INK, MUTED = "#257de0", "#f47230", "#c9c9c9", "#1f1f1f", "#6b6b6b"


def main():
    d = json.load(open(ROOT / "metrics" / "human_model_level.json"))
    pm, tau = d["per_model"], d["main"]["tau_vs_human"]
    n = len(pm)
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0), sharex=True, sharey=True)
    for ax, (k, name) in zip(axes, [("f1", "span F1"), ("default", "EL F1 + capped content credit")], strict=True):
        ax.plot([1, n], [1, n], color=GRAY, lw=1, zorder=1)
        for chat, color, lab in [(False, BLUE, "base"), (True, ORANGE, "chat")]:
            ms = [m for m in pm if m.endswith("_chat") == chat]
            ax.scatter([pm[m]["rank_human"] for m in ms], [pm[m][f"rank_{k}"] for m in ms], s=26, color=color,
                       edgecolor="white", linewidth=1.2, zorder=3, label=lab)
        ax.set_title(f"{name}: $\\tau$ = {tau[k]['estimate']:.2f}", fontsize=9, color=INK)
        ax.set_xlabel("rank by human-judged accuracy", fontsize=8, color=MUTED)
        ax.set_xlim(0, n + 1)
        ax.set_ylim(n + 1, 0)
        ax.tick_params(labelsize=7, colors=MUTED)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRAY)
    axes[0].set_ylabel("rank by score", fontsize=8, color=MUTED)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, ["base model (plain prompt)", "chat model (chat template)"], fontsize=7, frameon=False, ncol=2,
               loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"v2_fig_human_ranks.{ext}", dpi=200)
    print("wrote figures/v2_fig_human_ranks.pdf")


if __name__ == "__main__":
    main()
