"""Bootstrap confidence intervals on QK-share per adapter (32 layers each).

Tests whether the QK-share difference between en-SFT and non-Latin adapters
is statistically reliable. Also generates an updated Table 3 with CIs.
"""
import json
import numpy as np

LAYERWISE = "metrics/lora_delta_layerwise.json"
N_BOOT = 10_000
RNG = np.random.default_rng(42)

ADAPTERS = ["en-SFT", "ar-SFT", "zh-SFT", "hi-SFT", "th-SFT", "de-SFT"]


def load_qk_shares(path):
    """Return dict: adapter -> np.array of shape (32,) with per-layer qk_share."""
    raw = json.load(open(path))
    out = {}
    for adapter in ADAPTERS:
        layers = raw[adapter]
        shares = np.array([layers[str(i)]["qk_share"] for i in range(len(layers))])
        out[adapter] = shares
    return out


def bootstrap_mean_ci(arr, n_boot=N_BOOT, alpha=0.05):
    """Return (mean, lo, hi) via percentile bootstrap resampling over arr."""
    means = np.array([
        RNG.choice(arr, size=len(arr), replace=True).mean()
        for _ in range(n_boot)
    ])
    lo = np.percentile(means, 100 * alpha / 2)
    hi = np.percentile(means, 100 * (1 - alpha / 2))
    return arr.mean(), lo, hi


def bootstrap_diff_pvalue(arr_a, arr_b, n_boot=N_BOOT):
    """Two-sided permutation p-value under H0: means equal.

    Proper permutation test: shuffle the pooled array and partition into
    non-overlapping groups of the original sizes (no element in both groups).
    """
    obs_diff = arr_b.mean() - arr_a.mean()
    pooled = np.concatenate([arr_a, arr_b])
    n_a = len(arr_a)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        perm = RNG.permutation(pooled)
        diffs[i] = perm[n_a:].mean() - perm[:n_a].mean()
    # Two-sided: fraction of |permuted diffs| >= |obs_diff|
    p = (np.abs(diffs) >= np.abs(obs_diff)).mean()
    return p


def main():
    shares = load_qk_shares(LAYERWISE)

    print("=" * 64)
    print(f"QK-share bootstrap analysis  (n_layers=32, n_boot={N_BOOT})")
    print("=" * 64)

    results = {}
    for adapter in ADAPTERS:
        mean, lo, hi = bootstrap_mean_ci(shares[adapter])
        results[adapter] = (mean, lo, hi)
        peak_layer = int(np.argmax(shares[adapter]))
        print(f"  {adapter:8s}  mean={mean:.4f}  95% CI [{lo:.4f}, {hi:.4f}]  peak_layer={peak_layer}")

    print()
    print("Significance tests (vs en-SFT, two-sided permutation):")
    en = shares["en-SFT"]
    for adapter in ADAPTERS[1:]:
        p = bootstrap_diff_pvalue(en, shares[adapter])
        obs_diff = shares[adapter].mean() - en.mean()
        sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
        print(f"  {adapter:8s} vs en-SFT: Δ={obs_diff:+.4f}  p={p:.4f}  {sig}")

    print()
    print("LaTeX table rows with 95% CI:")
    print(r"\textbf{Adapter} & \textbf{QK share (mean ± 95\% CI)} & \textbf{Peak layer} \\")
    peak_layers = {"en-SFT": 22, "ar-SFT": 23, "zh-SFT": 23, "hi-SFT": 22, "th-SFT": 18, "de-SFT": None}
    for adapter in ADAPTERS:
        mean, lo, hi = results[adapter]
        margin = (hi - lo) / 2
        row = f"{adapter:8s} & {mean:.3f} $\\pm$ {margin:.3f} & {peak_layers[adapter]} \\\\"
        print(row)

    # Save for paper integration (includes p-values vs en-SFT)
    import json as _json
    out = {a: {"mean": float(results[a][0]), "ci_lo": float(results[a][1]),
               "ci_hi": float(results[a][2])} for a in ADAPTERS}
    for adapter in ADAPTERS[1:]:
        p = bootstrap_diff_pvalue(en, shares[adapter])
        obs_diff = float(shares[adapter].mean() - en.mean())
        out[adapter]["p_vs_en"] = float(p)
        out[adapter]["delta_vs_en"] = obs_diff
    with open("metrics/qk_bootstrap_ci.json", "w") as f:
        _json.dump(out, f, indent=2)
    print("\nSaved -> metrics/qk_bootstrap_ci.json")


if __name__ == "__main__":
    main()
