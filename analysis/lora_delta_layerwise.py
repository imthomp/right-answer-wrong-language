"""Layer-wise LoRA weight-delta analysis.

Extends lora_delta.py to report per-layer relative Frobenius norms, answering:
WHERE in the model does each adapter concentrate its changes?

For each adapter × layer, we compute:
  rel_norm(layer)  = Σ_{module} ‖ΔW‖_F / ‖W_base‖_F
  qk_share(layer)  = (q_rel + k_rel) / (q_rel + k_rel + v_rel + o_rel)

Key question: do ar/zh/hi/th-SFT modify different layers than en-SFT?
If non-English adapters show larger relative changes in middle layers
(where cross-lingual abstraction is known to concentrate), that localizes
the span-reading skill anatomically within the transformer.

Outputs:
  metrics/lora_delta_layerwise.json  — per-layer data for all adapters
  figures/fig8_layerwise.png         — line chart: layer vs total rel norm,
                                       one line per adapter
"""

import os
import json
import sys

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

sys_path_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, sys_path_dir)
from analysis.lora_delta import load_adapter_deltas, load_base_norms

# ---------------------------------------------------------------------------
# Adapters to compare. Run phaseI jobs before adding hi/th entries.
# ---------------------------------------------------------------------------
ADAPTERS = {
    "en-SFT":  ("models/llama3.1_finetuned",          "meta-llama/Llama-3.1-8B"),
    "ar-SFT":  ("models/llama3.1_finetuned_xling_ar",  "meta-llama/Llama-3.1-8B"),
    "zh-SFT":  ("models/llama3.1_finetuned_xling_zh",  "meta-llama/Llama-3.1-8B"),
    "hi-SFT":  ("models/llama3.1_finetuned_xling_hi",  "meta-llama/Llama-3.1-8B"),
    "th-SFT":  ("models/llama3.1_finetuned_xling_th",  "meta-llama/Llama-3.1-8B"),
    "de-SFT":  ("models/llama3.1_finetuned_xling_de",  "meta-llama/Llama-3.1-8B"),
}

RETRIEVAL = {"q_proj", "k_proj"}
CONTENT   = {"v_proj", "o_proj"}

# Validated categorical palette (dataviz skill, slots 1-5).
COLORS = {
    "en-SFT": "#9e9e9e",   # gray — the baseline, intentionally recessive
    "ar-SFT": "#eda100",
    "zh-SFT": "#2a78d6",
    "hi-SFT": "#1baf7a",
    "th-SFT": "#e34948",
    "de-SFT": "#9b59b6",   # purple — Latin-script control
}
LINESTYLES = {
    "en-SFT": "--",
    "ar-SFT": "-",
    "zh-SFT": "-",
    "hi-SFT": "-",
    "th-SFT": "-",
    "de-SFT": ":",         # dotted — distinguishes Latin control from non-Latin adapters
}


def layerwise_stats(adapter_path, model_id):
    """Return per-layer dict with total_rel, qk_rel, vo_rel, qk_share."""
    deltas     = load_adapter_deltas(adapter_path)
    base_norms = load_base_norms(model_id)

    layers = sorted({layer for (layer, _) in deltas})
    result = {}
    for layer in layers:
        qk_rel = vo_rel = 0.0
        for module in ("q_proj", "k_proj", "v_proj", "o_proj"):
            dW  = deltas.get((layer, module))
            if dW is None:
                continue
            bn  = base_norms.get((layer, module), float("nan"))
            rel = (torch.linalg.norm(dW).item() / bn) if (bn and bn == bn) else float("nan")
            if module in RETRIEVAL:
                qk_rel += rel
            else:
                vo_rel += rel
        total_rel = qk_rel + vo_rel
        result[layer] = {
            "total_rel": total_rel,
            "qk_rel":    qk_rel,
            "vo_rel":    vo_rel,
            "qk_share":  (qk_rel / total_rel) if total_rel > 0 else float("nan"),
        }
    return result


def plot(all_stats, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), dpi=200)

    for name, stats in all_stats.items():
        if not stats:
            continue
        layers    = sorted(stats)
        total_rel = [stats[l]["total_rel"] for l in layers]
        qk_share  = [stats[l]["qk_share"]  for l in layers]
        color = COLORS.get(name, "#555555")
        ls    = LINESTYLES.get(name, "-")
        lw    = 1.4 if name == "en-SFT" else 1.8

        axes[0].plot(layers, total_rel, color=color, linestyle=ls,
                     linewidth=lw, label=name)
        axes[1].plot(layers, qk_share,  color=color, linestyle=ls,
                     linewidth=lw, label=name)

    axes[0].set_title("Total relative change per layer", fontsize=10)
    axes[0].set_xlabel("Layer", fontsize=9)
    axes[0].set_ylabel("Σ ‖ΔW‖ / ‖W_base‖", fontsize=9)

    axes[1].set_title("Retrieval projection share per layer", fontsize=10)
    axes[1].set_xlabel("Layer", fontsize=9)
    axes[1].set_ylabel("(q+k)_rel / total_rel", fontsize=9)
    axes[1].yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))
    axes[1].axhline(0.5, color="#cccccc", linewidth=0.8, zorder=0)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Saved figure -> {out_path}")


def main():
    all_stats = {}
    missing   = []

    for name, (adapter_path, model_id) in ADAPTERS.items():
        if not os.path.isdir(adapter_path):
            print(f"  SKIP {name}: {adapter_path} not found (run training job first)")
            missing.append(name)
            continue
        print(f"  Computing layer-wise stats for {name} ...", flush=True)
        all_stats[name] = layerwise_stats(adapter_path, model_id)

    if not all_stats:
        print("No adapters found. Run phaseI training jobs first.")
        return

    os.makedirs("metrics", exist_ok=True)
    out_json = "metrics/lora_delta_layerwise.json"
    with open(out_json, "w") as f:
        json.dump(all_stats, f, indent=2)
    print(f"Saved data -> {out_json}")

    if missing:
        print(f"\nNote: {missing} adapters were missing and excluded from the plot.")
        print("Re-run after phaseI jobs complete to get the full 5-adapter comparison.")

    plot(all_stats, "figures/fig8_layerwise.png")

    # Print summary table
    print(f"\n{'adapter':<10}  {'layers':>6}  {'mean_total_rel':>14}  {'mean_qk_share':>13}")
    print("-" * 52)
    for name, stats in all_stats.items():
        if not stats:
            continue
        layers = sorted(stats)
        mtr = np.mean([stats[l]["total_rel"] for l in layers])
        mqk = np.mean([stats[l]["qk_share"]  for l in layers if stats[l]["qk_share"] == stats[l]["qk_share"]])
        print(f"{name:<10}  {len(layers):>6}  {mtr:>14.4f}  {mqk:>13.3f}")


if __name__ == "__main__":
    main()
