"""Ranking-shift figure: the 39-model harness pool (33 main + larger models), ranked by span F1, SA F1 and
content credit on the non-Latin MLQA tasks. Same pool and scores as analysis/scale_large_analysis.py
(harness_robustness.score); asserts that the ranks it plots match the macros' Qwen2.5-72B-Instruct ranks.
Writes figures/v2_fig_rankshift.pdf (and .png).
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import harness_robustness as hr  # noqa: E402

BLUE, ORANGE, GRAY, INK, MUTED = "#257de0", "#f47230", "#c9c9c9", "#1f1f1f", "#6b6b6b"


def pool():
    main = json.load(open(ROOT / "metrics" / "scale_summary.json"))
    large = json.load(open(ROOT / "metrics" / "scale_large_summary.json"))["runs"]
    names = [n for n in main["per_model_runs"] if "mlqa_sa_nonlatin" in main["runs"][n]]
    names += [n for n, r in large.items() if r["chat"] or r["base"]]
    info = {n: main["runs"].get(n) or large[n] for n in names}
    return names, info


def main():
    names, info = pool()
    data = {n: hr.load_model(n) for n in names}
    scores = {m: np.array([hr.score(data[n], m) for n in names]) for m in ("f1", "sa", "cx")}
    ranks = {m: stats.rankdata(-v) for m, v in scores.items()}
    q = names.index("qwen25_72b_inst_chat")
    m = json.load(open(ROOT / "latex" / "macros_v2.json"))
    val = lambda k: m[k]["value"] if isinstance(m[k], dict) else m[k]
    assert len(names) == int(val("LgPoolN"))
    assert f"{int(ranks['f1'][q])}th" == val("LgQwenSevTwoInstRankStd"), ranks["f1"][q]
    assert int(ranks["cx"][q]) == int(val("LgQwenSevTwoInstRankCx").rstrip("thsrdn")), ranks["cx"][q]

    instruct = np.array([not (info[n].get("base") or info[n].get("kind") == "base") for n in names])
    fig, ax = plt.subplots(figsize=(3.3, 3.6))
    xs = [0, 1, 2]
    for i in range(len(names)):
        if i == q:
            continue
        ax.plot(xs, [ranks[k][i] for k in ("f1", "sa", "cx")], color=BLUE if instruct[i] else ORANGE,
                lw=0.9, alpha=0.45, solid_capstyle="round")
    ax.plot(xs, [ranks[k][q] for k in ("f1", "sa", "cx")], color=BLUE, lw=2.2, marker="o", ms=4,
            markeredgecolor="white", markeredgewidth=0.8, zorder=5)
    ax.annotate("Qwen2.5-72B-\nInstruct", (2, ranks["cx"][q]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=7, color=INK)
    ax.set_xticks(xs, ["Span F1", "SA F1", "Content\ncredit"], fontsize=8, color=INK)
    ax.set_ylim(len(names) + 1, 0)
    ax.set_yticks([1, 10, 20, 30, len(names)])
    ax.tick_params(axis="y", labelsize=7, colors=MUTED, length=0)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Rank (1 = best)", fontsize=8, color=MUTED)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    ax.set_xlim(-0.15, 2.75)
    ax.plot([], [], color=BLUE, lw=1.5, label="instruction-tuned")
    ax.plot([], [], color=ORANGE, lw=1.5, label="base")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=7, handlelength=1.5,
              borderaxespad=0.2)
    fig.tight_layout()
    out = ROOT / "figures" / "v2_fig_rankshift"
    fig.savefig(f"{out}.pdf")
    fig.savefig(f"{out}.png", dpi=200)
    print(out, len(names), "models; Qwen2.5-72B-Instruct ranks", [int(ranks[k][q]) for k in ("f1", "sa", "cx")])


if __name__ == "__main__":
    main()
