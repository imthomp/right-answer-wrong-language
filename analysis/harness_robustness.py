"""Robustness of the lm-evaluation-harness ranking result (persona review, round 3).

Per-model set as in scale_analysis.py (instruct models with their chat template, base models without),
forward MLQA tasks over the non-Latin contexts (ar, zh, hi); a model's score is the mean over the three
languages of its per-language mean, as in scale_analysis.py. Reports:
  noise      Kendall's tau between the harness ranking and harness rankings on item-resampled data
             (same resample for every model): how much reordering sampling noise alone produces
  tau_ci     bootstrap CI of tau(harness, fair) under the same resampling
  clean      tau and models moving >= 5 places after dropping runs with many empty or very long answers
  by_kind    tau within base models and within instruct models
  closed     closed-book control (mlqa_sa_cb_*: same prompt with the passage removed): each model's
             closed-book fair score, and tau(harness, fair) when credit for items the model also answers
             without the passage (closed-book SA F1 >= 0.5) is removed
Writes metrics/harness_robustness.json.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from scale_analysis import GAIN_THRESH, TOP_K, configs, load_samples, RES, LONG_CHARS, MOVE_THRESH  # noqa: E402

LANGS = ["ar", "zh", "hi"]
N_BOOT = 2000
DEGENERATE_PCT = 10   # a run is degenerate if >10% of its non-Latin answers are empty or >= LONG_CHARS chars


def pred_of(x):
    r = x["filtered_resps"][0]
    return r if isinstance(r, str) else r[0]


from content_credit import _cnorm, contains  # noqa: E402,F401  (shared rule; see that module)


def _first(pred):
    """First sentence or line. Sentence ends: . ! ? and the Chinese (\u3002 \uff01 \uff1f), Devanagari (\u0964, danda)
    and Arabic (\u061f) marks; before 2026-12-24 only . ! ? and \u3002 (followed by a space), so Hindi answers were
    never cut (regression test in tests/test_content_credit.py)."""
    return re.split(r"(?<=[.!?])\s+|(?<=[\u3002\uff01\uff1f\u0964\u061f])\s*|\n", pred.strip())[0]


def _best_f1(pred, golds, lang):
    from lm_eval.tasks.mlqa.utils import f1_score
    return max((f1_score(pred, g, lang) for g in golds), default=0.0)


def _is_preamble(pred):
    """A short line ending in a colon ("Here is the answer:"): the answer itself was cut off. Upper bound."""
    p = pred.strip()
    return bool(p) and len(p) < 60 and p.endswith(":")


def load_model(name, prefix="mlqa_sa"):
    out = {}
    for l in LANGS:
        s = load_samples(RES / f"{prefix}_{name}", f"{prefix}_{l}_en")
        if s is None:
            return None
        out[l] = {"id": [x["doc"]["id"] for x in s], "f1": np.array([x["f1"] for x in s], float),
                  "sa": np.array([x["f1_sa"] for x in s], float),
                  "bad": np.array([(not pred_of(x).strip()) or len(pred_of(x)) >= LONG_CHARS for x in s]),
                  "preamble": np.array([_is_preamble(pred_of(x)) for x in s]),
                  # verbose answers cut to their first sentence before scoring (format vs. language)
                  "sa_first": np.array([max(_best_f1(_first(pred_of(x)), x["doc"]["answers"], l),
                                            _best_f1(_first(pred_of(x)), x["doc"]["alt_answers"], "en")) for x in s]),
                  # content credit insensitive to answer length/format: passage-language reference only, or either
                  "cn": np.array([contains(pred_of(x), x["doc"]["answers"]) for x in s]),
                  "cx": np.array([contains(pred_of(x), x["doc"]["answers"] + x["doc"]["alt_answers"]) for x in s]),
                  # sensitivity: content credit on the first sentence only (length cap), and with one-character
                  # Chinese references matched as whole words only
                  "cx_first": np.array([contains(_first(pred_of(x)), x["doc"]["answers"] + x["doc"]["alt_answers"])
                                        for x in s]),
                  "cx_min2": np.array([contains(pred_of(x), x["doc"]["answers"] + x["doc"]["alt_answers"], 2)
                                       for x in s])}
        # recommended default: EL F1, raised to 1 when the first sentence contains either reference
        out[l]["default"] = np.maximum(out[l]["sa"], out[l]["cx_first"])
    return out


def score(d, key, idx=None):
    return float(np.mean([(d[l][key] if idx is None else d[l][key][idx[l]]).mean() for l in LANGS]))


def moved(a, b):
    return int((np.abs(stats.rankdata(-a) - stats.rankdata(-b)) >= MOVE_THRESH).sum())


def main():
    cfg = configs()
    names = [n for n, r in cfg.items() if r["chat"] or r["kind"] == "base"]
    data = {n: load_model(n) for n in names}
    names = [n for n in names if data[n] is not None]
    ref = data[names[0]]
    for n in names:   # paired resampling needs identical item order
        for l in LANGS:
            assert data[n][l]["id"] == ref[l]["id"], f"{n} {l}: item order differs"
    std = np.array([score(data[n], "f1") for n in names])
    fair = np.array([score(data[n], "sa") for n in names])
    out = {"n_models": len(names), "tau": float(stats.kendalltau(std, fair)[0]), "moved": moved(std, fair)}

    rng = np.random.default_rng(7)
    noise_tau, noise_moved, boot_tau = [], [], []
    for _ in range(N_BOOT):
        idx = {l: rng.integers(0, len(ref[l]["id"]), len(ref[l]["id"])) for l in LANGS}
        s_b = np.array([score(data[n], "f1", idx) for n in names])
        f_b = np.array([score(data[n], "sa", idx) for n in names])
        noise_tau.append(stats.kendalltau(std, s_b)[0])
        noise_moved.append(moved(std, s_b))
        boot_tau.append(stats.kendalltau(s_b, f_b)[0])
    out["noise"] = {"tau_median": float(np.median(noise_tau)), "tau_p2_5": float(np.percentile(noise_tau, 2.5)),
                    "moved_median": float(np.median(noise_moved)), "moved_max": int(max(noise_moved))}
    lo, hi = np.percentile(boot_tau, [2.5, 97.5])
    out["tau_ci"] = [float(lo), float(hi)]

    cn = np.array([score(data[n], "cn") for n in names]); cx = np.array([score(data[n], "cx") for n in names])
    out["containment"] = {
        "tau_harness_cx": float(stats.kendalltau(std, cx)[0]), "moved_harness_cx": moved(std, cx),
        "tau_harness_cn": float(stats.kendalltau(std, cn)[0]), "moved_harness_cn": moved(std, cn),
        "tau_cn_cx": float(stats.kendalltau(cn, cx)[0]), "moved_cn_cx": moved(cn, cx),
        "gain_cn_cx": float(100 * (cx - cn).mean()),
        # Table 1 row: containment of either reference vs. the harness score
        "gain_harness_cx": float(100 * (cx - std).mean()), "n_gain10_cx": int((100 * (cx - std) >= GAIN_THRESH).sum()),
        "top5_kept_cx": len({names[i] for i in np.argsort(-std)[:TOP_K]} & {names[i] for i in np.argsort(-cx)[:TOP_K]})}
    # answers that are only a preamble line ("Here is the answer:"), cut by the harness's first-newline stop
    pre = {n: 100 * np.mean(np.concatenate([data[n][l]["preamble"] for l in LANGS])) for n in names}
    out["preamble"] = {"mean_pct": float(np.mean(list(pre.values()))), "max_pct": float(max(pre.values())),
                       "max_model": max(pre, key=pre.get)}
    sf = np.array([score(data[n], "sa_first") for n in names])
    out["first_sentence"] = {"tau_harness_sa_first": float(stats.kendalltau(std, sf)[0]), "moved": moved(std, sf),
                             "mean_gain": float(100 * (sf - std).mean())}
    bad = {n: 100 * np.mean(np.concatenate([data[n][l]["bad"] for l in LANGS])) for n in names}
    keep = [i for i, n in enumerate(names) if bad[n] <= DEGENERATE_PCT]
    out["clean"] = {"n_models": len(keep), "dropped": [n for n in names if bad[n] > DEGENERATE_PCT],
                    "tau": float(stats.kendalltau(std[keep], fair[keep])[0]), "moved": moved(std[keep], fair[keep]),
                    "threshold_pct": DEGENERATE_PCT}
    for kind in ["base", "instruct"]:
        ii = [i for i, n in enumerate(names) if (cfg[n]["kind"] == "base") == (kind == "base")]
        out.setdefault("by_kind", {})[kind] = {"n_models": len(ii),
                                               "tau": float(stats.kendalltau(std[ii], fair[ii])[0]),
                                               "moved": moved(std[ii], fair[ii])}

    cb = {n: load_model(n, "mlqa_sa_cb") for n in names}
    have = [i for i, n in enumerate(names) if cb[names[i]] is not None]
    if have:
        for n in [names[i] for i in have]:
            for l in LANGS:
                assert cb[n][l]["id"] == ref[l]["id"], f"{n} {l}: closed-book item order differs"
        cb_fair = np.array([score(cb[names[i]], "sa") for i in have])
        # remove credit on items the model also answers correctly without the passage
        read = np.array([float(np.mean([(data[names[i]][l]["sa"] * (cb[names[i]][l]["sa"] < 0.5)).mean()
                                        for l in LANGS])) for i in have])
        read_std = np.array([float(np.mean([(data[names[i]][l]["f1"] * (cb[names[i]][l]["sa"] < 0.5)).mean()
                                            for l in LANGS])) for i in have])
        # stricter variant: remove credit wherever the closed-book answer gets any SA credit (> 0)
        read_any = np.array([float(np.mean([(data[names[i]][l]["sa"] * (cb[names[i]][l]["sa"] == 0)).mean()
                                            for l in LANGS])) for i in have])
        read_any_std = np.array([float(np.mean([(data[names[i]][l]["f1"] * (cb[names[i]][l]["sa"] == 0)).mean()
                                                for l in LANGS])) for i in have])
        s_h, f_h = std[have], fair[have]
        out["closed"] = {
            "n_models": len(have), "cb_fair_mean": float(100 * cb_fair.mean()), "cb_fair_max": float(100 * cb_fair.max()),
            "cb_fair_max_model": names[have[int(cb_fair.argmax())]],
            "fair_mean": float(100 * f_h.mean()), "gain_mean": float(100 * (f_h - s_h).mean()),
            "gain_reading_only_mean": float(100 * (read - read_std).mean()),
            "tau_reading_only": float(stats.kendalltau(read_std, read)[0]), "moved_reading_only": moved(read_std, read),
            "tau_same_models": float(stats.kendalltau(s_h, f_h)[0]),
            "gain_reading_any_mean": float(100 * (read_any - read_any_std).mean()),
            "tau_reading_any": float(stats.kendalltau(read_any_std, read_any)[0]), "moved_reading_any": moved(read_any_std, read_any),
        }
    json.dump(out, open(ROOT / "metrics" / "harness_robustness.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
