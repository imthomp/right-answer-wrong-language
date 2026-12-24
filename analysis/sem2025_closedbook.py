"""Closed-book floor for the rerun of Gorodissky, Sulem & Roth (*SEM 2025). NOT preregistered (added 2026-12-24).

Same models, prompts (their Regular prompt, demonstrations unchanged), decoding, answer cleaning and scores as
analysis/sem2025_gaps.py, but the test passage is removed (scripts/sem2025/build_closedbook.py), so any credit comes from
recall: XQuAD is translated SQuAD. If either-language credit closed the English-Contexts advantage through recall, the
closed-book runs would show it: credit on the English-Contexts side (question in X, answer in X allowed) that does not
need the passage. We report closed-book levels and gaps per score and the floor-adjusted gap (open minus closed-book,
per side). Models: the four run with vLLM (Aya-101 needs HF seq2seq generation and was not rerun).
Inputs: $SEM_ARCHIVE (gold, their metric), $SEM_CB/preds/<model>/<pair>.Closed-Book.json; metrics/sem2025_summary.json.
Output: metrics/sem2025_closedbook.json.
"""
import gzip
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import sem2025_gaps as G  # noqa: E402

SEM_CB = Path(os.environ.get("SEM_CB", "/nobackup/autodelete/usr/it238/sem2025_run/out_cb"))
MODELS = ["bloomz", "aya23_8b", "gemma2_9b_base", "mistral_nemo"]
SHOW = ["f1", "f1_seg", "sa", "sa_seg"]


def main():
    clean_output, f1_score = G.load_their_metric(G.ARCH / "their_evaluating_7f12aaa.py")
    gold = json.load(gzip.open(G.ARCH / "gold.json.gz", "rt", encoding="utf-8"))
    ids = sorted(r["id"] for r in gold["en_en"] if r["answerable"])
    openb = json.load(open(ROOT / "metrics" / "sem2025_summary.json"))["models"]
    G.PTYPE = "Closed-Book"
    out = {"models": {}}
    for m in MODELS:
        r = G.summarize(m, gold, ids, clean_output, f1_score, SEM_CB / "preds")
        o = openb[m]
        out["models"][m] = {k: {"cb_eq": r[k]["eq"], "cb_ec": r[k]["ec"], "cb_gap": r[k]["gap"], "cb_gap_ci": r[k]["gap_ci"],
                                "open_gap": o[k]["gap"],
                                "adjusted_gap": (o[k]["ec"] - r[k]["ec"]) - (o[k]["eq"] - r[k]["eq"])}
                            for k in SHOW}
        v = out["models"][m]
        print(f"{m:16s} " + "  ".join(f"{k}: cb {v[k]['cb_eq']:.1f}/{v[k]['cb_ec']:.1f} gap {v[k]['cb_gap']:+.1f} "
                                      f"open {v[k]['open_gap']:+.1f} adj {v[k]['adjusted_gap']:+.1f}" for k in ["f1", "sa"]))
    out["max_abs_cb_gap_sa"] = max(abs(v["sa"]["cb_gap"]) for v in out["models"].values())
    out["max_cb_level_sa"] = max(max(v["sa"]["cb_eq"], v["sa"]["cb_ec"]) for v in out["models"].values())
    json.dump(out, open(ROOT / "metrics" / "sem2025_closedbook.json", "w"), indent=1)


if __name__ == "__main__":
    main()
