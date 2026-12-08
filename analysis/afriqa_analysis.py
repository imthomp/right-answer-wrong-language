"""AfriQA in lm-evaluation-harness: how much credit the stock span score withholds from answers in the question's
language. Feeds the Afriqa* macros (generate_macros_v2.py) once the full run exists.

Setting: harness_tasks/afriqa_sa (stock afrobench AfriQA prompt 1, zero-shot, greedy; question in one of nine African
languages, gold passage in English, French for Fon). Runs: scripts/scale_vllm.sh with TASKS=afriqa_sa plus the stock
afriqa_<lang>_prompt_1 tasks (Swahili has no stock task that builds), OUTTAG=afriqa -> results_scale/afriqa_<name>/.

Per model, items pooled over the nine languages (each item once):
  f1, f1_sa, contains   means (x100) of the per-item scores logged by the companion task
  gain                  f1_sa - f1, with a 95% percentile bootstrap over items (2,000 draws, seed 7)
  lang_output_pct       share of answers matching the question-language reference better than the passage one,
                        among items whose two references differ
  per_lang              the same means per language
Check (fails loudly): where the stock task ran, its filtered answers equal the companion's item by item (the
companion's f1 uses the stock normalization, so equal answers give the stock F1).
Output: metrics/afriqa_summary.json.
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results_scale"
OUT = ROOT / "metrics" / "afriqa_summary.json"
LANGS = ["bem", "fon", "hau", "ibo", "kin", "swa", "twi", "yor", "zul"]
N_BOOT, SEED = 2000, 7


def load(path):
    return {int(r["doc_id"]): r for r in map(json.loads, open(path))}


def one(model_dir, task):
    files = sorted(model_dir.glob(f"*/samples_{task}_*.jsonl"))
    assert len(files) <= 1, files
    return load(files[0]) if files else None


def check_stock(comp, stock):
    assert set(comp) == set(stock), "item sets differ"
    for i in comp:
        assert comp[i]["filtered_resps"] == stock[i]["filtered_resps"], f"answer differs at doc {i}"


def mean(xs):
    return 100 * sum(xs) / len(xs)


def boot(diffs, rng):
    n = len(diffs)
    draws = sorted(mean([diffs[rng.randrange(n)] for _ in range(n)]) for _ in range(N_BOOT))
    return [draws[int(0.025 * N_BOOT)], draws[int(0.975 * N_BOOT) - 1]]


def summarize_model(model_dir, rng):
    items, per_lang, checked = [], {}, []
    for lang in LANGS:
        comp = one(model_dir, f"afriqa_sa_{lang}")
        assert comp is not None, f"{model_dir.name}: no afriqa_sa_{lang}"
        stock = one(model_dir, f"afriqa_{lang}_prompt_1")
        if stock is not None:
            check_stock(comp, stock)
            checked.append(lang)
        rows = [{k: float(r[k]) for k in ("f1", "f1_sa", "contains", "refs_differ", "lang_output")} for r in comp.values()]
        items += rows
        per_lang[lang] = {"n": len(rows), "f1": mean([r["f1"] for r in rows]), "f1_sa": mean([r["f1_sa"] for r in rows]),
                          "contains": mean([r["contains"] for r in rows])}
    diff = [r["f1_sa"] - r["f1"] for r in items]
    differ = [r for r in items if r["refs_differ"]]
    return {"n": len(items), "f1": mean([r["f1"] for r in items]), "f1_sa": mean([r["f1_sa"] for r in items]),
            "contains": mean([r["contains"] for r in items]), "gain": mean(diff), "gain_ci": boot(diff, rng),
            "n_refs_differ": len(differ), "lang_output_pct": mean([r["lang_output"] for r in differ]),
            "per_lang": per_lang, "stock_checked": checked}


def main():
    rng = random.Random(SEED)
    out = {}
    for d in sorted(RES.glob("afriqa_*")):
        try:
            out[d.name.removeprefix("afriqa_")] = summarize_model(d, rng)
        except AssertionError as e:
            print(f"skip {d.name}: {e}", file=sys.stderr)
    OUT.write_text(json.dumps(out, indent=1))
    for m, r in out.items():
        print(f"{m:24s} F1 {r['f1']:5.1f}  SA {r['f1_sa']:5.1f}  gain {r['gain']:+5.1f} "
              f"[{r['gain_ci'][0]:+.1f}, {r['gain_ci'][1]:+.1f}]  contains {r['contains']:5.1f}  "
              f"q-lang answers {r['lang_output_pct']:4.1f}%  stock checked {len(r['stock_checked'])}/8", file=sys.stderr)


if __name__ == "__main__":
    main()
