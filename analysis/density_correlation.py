"""Compute training-language tokenization density vs. transfer F1 correlation.

Three analyses:
  A. All 20 cells (5 adapters × 4 test langs)
  B. 16 non-Latin adapter cells (ar/zh/hi/th adapters × 4 test langs)
  C. 12 off-diagonal non-Latin cells (exclude in-language matched pairs)

Reports Pearson r, p-value, and 95% CI via bootstrap, for each analysis.
"""
import json
import numpy as np
from scipy import stats

# Transfer matrix from paper results
MATRIX = {
    "en":  {"ar": 18.6, "zh": 33.5, "hi": 27.6, "th": 28.1},
    "ar":  {"ar": 41.8, "zh": 44.3, "hi": 42.4, "th": 41.4},
    "zh":  {"ar": 42.5, "zh": 57.6, "hi": 40.9, "th": 55.5},
    "hi":  {"ar": 23.1, "zh": 26.6, "hi": 35.3, "th": 31.6},
    "th":  {"ar": 45.1, "zh": 48.5, "hi": 52.0, "th": 63.4},
}

# Tokenization density (tokens/char, Llama-3.1-8B BPE)
DENSITY = json.load(open("metrics/tokenization_density.json"))

TEST_LANGS = ["ar", "zh", "hi", "th"]
TRAIN_LANGS_ALL = ["en", "ar", "zh", "hi", "th"]
TRAIN_LANGS_NONLATIN = ["ar", "zh", "hi", "th"]

RNG = np.random.default_rng(42)
N_BOOT = 10_000


def make_dataset(train_langs, exclude_diagonal=False):
    """Build (training_density, F1) pairs."""
    xs, ys, labels = [], [], []
    for tr in train_langs:
        for te in TEST_LANGS:
            if exclude_diagonal and tr == te:
                continue
            xs.append(DENSITY[tr])
            ys.append(MATRIX[tr][te])
            labels.append(f"{tr}-SFT→{te}")
    return np.array(xs), np.array(ys), labels


def bootstrap_r_ci(x, y, n_boot=N_BOOT, alpha=0.05):
    """Bootstrap 95% CI for Pearson r."""
    n = len(x)
    rs = []
    for _ in range(n_boot):
        idx = RNG.integers(0, n, size=n)
        r, _ = stats.pearsonr(x[idx], y[idx])
        rs.append(r)
    lo = np.percentile(rs, 100 * alpha / 2)
    hi = np.percentile(rs, 100 * (1 - alpha / 2))
    return lo, hi


def report(label, x, y, labels):
    r, p = stats.pearsonr(x, y)
    ci_lo, ci_hi = bootstrap_r_ci(x, y)
    print(f"\n{label} (n={len(x)}):")
    print(f"  Pearson r = {r:.3f}  p = {p:.4f}  95% CI [{ci_lo:.3f}, {ci_hi:.3f}]")
    # Show a few data points
    order = np.argsort(x)
    for i in order:
        print(f"  density={x[i]:.3f}  F1={y[i]:.1f}  ({labels[i]})")
    return r, p, ci_lo, ci_hi


def main():
    print("=" * 64)
    print("Training-language density vs. transfer F1 correlations")
    print("=" * 64)

    # Analysis A: all 20 cells
    xa, ya, la = make_dataset(TRAIN_LANGS_ALL)
    rA, pA, loA, hiA = report("A. All 20 cells (incl. en-SFT)", xa, ya, la)

    # Analysis B: 16 non-Latin adapter cells
    xb, yb, lb = make_dataset(TRAIN_LANGS_NONLATIN)
    rB, pB, loB, hiB = report("B. 16 non-Latin cells (ar/zh/hi/th adapters)", xb, yb, lb)

    # Analysis C: 12 off-diagonal non-Latin cells
    xc, yc, lc = make_dataset(TRAIN_LANGS_NONLATIN, exclude_diagonal=True)
    rC, pC, loC, hiC = report("C. 12 off-diagonal non-Latin cells", xc, yc, lc)

    # Summary table
    print("\n" + "=" * 64)
    print("SUMMARY")
    print(f"  A (n=20): r={rA:.3f}  p={pA:.4f}  95% CI [{loA:.3f}, {hiA:.3f}]")
    print(f"  B (n=16): r={rB:.3f}  p={pB:.4f}  95% CI [{loB:.3f}, {hiB:.3f}]")
    print(f"  C (n=12): r={rC:.3f}  p={pC:.4f}  95% CI [{loC:.3f}, {hiC:.3f}]")

    results = {
        "A_n20": {"r": rA, "p": pA, "ci_lo": loA, "ci_hi": hiA, "n": 20},
        "B_n16": {"r": rB, "p": pB, "ci_lo": loB, "ci_hi": hiB, "n": 16},
        "C_n12": {"r": rC, "p": pC, "ci_lo": loC, "ci_hi": hiC, "n": 12},
    }
    with open("metrics/density_correlation.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved -> metrics/density_correlation.json")


if __name__ == "__main__":
    main()
