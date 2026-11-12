"""Figure for Section 4: ranks of the main-study models under the harness score (span F1), SA F1 and
content credit (contains either reference), MLQA with English questions over ar/zh/hi passages.
One line per model; models moving MOVE_THRESH+ places between span F1 and SA F1 are drawn in color.
Reads the per-sample logs in results_scale/ (the same runs as metrics/scale_summary.json) and writes
figures/v2_fig_harness_ranks.pdf.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from scale_analysis import configs, load_samples, RES, MOVE_THRESH  # noqa: E402
from harness_robustness import contains, pred_of  # noqa: E402


def main():
    cfg = configs()
    names = [n for n, r in cfg.items() if r["chat"] or r["kind"] == "base"]
    f1, sa, cx = {}, {}, {}
    for n in names:
        a, b, c = [], [], []
        for l in ["ar", "zh", "hi"]:
            s = load_samples(RES / f"mlqa_sa_{n}", f"mlqa_sa_{l}_en")
            a.append(np.mean([x["f1"] for x in s])); b.append(np.mean([x["f1_sa"] for x in s]))
            c.append(np.mean([contains(pred_of(x), x["doc"]["answers"] + x["doc"]["alt_answers"]) for x in s]))
        f1[n], sa[n], cx[n] = np.mean(a), np.mean(b), np.mean(c)
    rank = lambda d: dict(zip(names, stats.rankdata([-d[n] for n in names])))
    r1, r2, r3 = rank(f1), rank(sa), rank(cx)
    fig, ax = plt.subplots(figsize=(3.3, 3.6))
    for n in names:
        moved = abs(r1[n] - r2[n]) >= MOVE_THRESH
        base = cfg[n]["kind"] == "base"
        color = ("#c0392b" if base else "#2471a3") if moved else "#bbbbbb"
        ax.plot([0, 1, 2], [r1[n], r2[n], r3[n]], color=color, lw=1.4 if moved else 0.8,
                marker="o", ms=2.5, zorder=3 if moved else 1)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["Span F1\n(harness)", "SA F1", "Content\ncredit"], fontsize=8)
    ax.set_ylim(len(names) + 0.5, 0.5); ax.set_ylabel("Rank (1 = best)", fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.plot([], [], color="#c0392b", label="base, moved")
    ax.plot([], [], color="#2471a3", label="instruction-tuned, moved")
    ax.plot([], [], color="#bbbbbb", label=f"moved < {MOVE_THRESH}")
    ax.legend(fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, handlelength=1.2)
    out = ROOT / "figures" / "v2_fig_harness_ranks.pdf"
    fig.savefig(out, bbox_inches="tight"); print("wrote", out)


if __name__ == "__main__":
    main()
