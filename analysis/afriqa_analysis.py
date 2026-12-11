"""AfriQA in lm-evaluation-harness: how much credit the stock span score withholds from answers in the question's
language. Feeds the Afriqa* macros (generate_macros_v2.py) once the full run exists.

Setting: harness_tasks/afriqa_sa (stock afrobench AfriQA prompt 1, zero-shot, greedy; question in one of nine African
languages, gold passage in English, French for Fon). Runs: scripts/scale_vllm.sh with TASKS=afriqa_sa plus the stock
afriqa_<lang>_prompt_1 tasks (Swahili has no stock task that builds), OUTTAG=afriqa -> results_scale/afriqa_<name>/;
stock tasks may instead be run on their own (OUTTAG=afriqa_stock -> results_scale/afriqa_stock_<name>/).

Per model, items pooled over the nine languages (each item once):
  f1, f1_sa, contains   means (x100) of the per-item scores logged by the companion task
  gain                  f1_sa - f1, with a 95% percentile bootstrap over items (2,000 draws, seed 7)
  lang_output_pct       share of answers matching the question-language reference better than the passage one,
                        among items whose two references differ
  per_lang              the same means per language
Check (fails loudly) where the stock task ran: same items and the same prompt and generation arguments item by
item, and our f1 on the stock run's own answers equals the stock task's reported F1. Answers themselves need not be
identical when the two runs used different GPUs (vLLM greedy decoding is not batch- or hardware-invariant): the
share of identical answers is reported, not asserted (llama31_8b: companion on H100, stock on A100).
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


def f1_on(rows):
    sys.path.insert(0, str(ROOT / "harness_tasks" / "afriqa_sa"))
    from utils import f1_score
    return sum(f1_score(r["filtered_resps"][0], r["target"]) for r in rows) / len(rows)


def check_stock(comp, stock, stock_f1):
    """Prompts and items equal, our metric reproduces the stock F1; returns the share of identical answers (%)."""
    assert set(comp) == set(stock), "item sets differ"
    for i in comp:
        assert comp[i]["arguments"] == stock[i]["arguments"], f"prompt or generation arguments differ at doc {i}"
    assert abs(f1_on(list(stock.values())) - stock_f1) < 1e-9, "our f1 does not reproduce the stock F1"
    return 100 * sum(comp[i]["filtered_resps"] == stock[i]["filtered_resps"] for i in comp) / len(comp)


def stock_reported_f1(run_dir, task):
    files = sorted(run_dir.glob("*/results_*.json"))
    assert len(files) == 1, files
    return json.load(open(files[0]))["results"][task]["f1,remove_whitespace"]


def mean(xs):
    return 100 * sum(xs) / len(xs)


def boot(diffs, rng):
    n = len(diffs)
    draws = sorted(mean([diffs[rng.randrange(n)] for _ in range(n)]) for _ in range(N_BOOT))
    return [draws[int(0.025 * N_BOOT)], draws[int(0.975 * N_BOOT) - 1]]


def summarize_model(model_dir, rng):
    items, per_lang, checked = [], {}, {}
    for lang in LANGS:
        comp = one(model_dir, f"afriqa_sa_{lang}")
        assert comp is not None, f"{model_dir.name}: no afriqa_sa_{lang}"
        task, run_dir = f"afriqa_{lang}_prompt_1", model_dir
        stock = one(model_dir, task)
        stock_dir = model_dir.parent / model_dir.name.replace("afriqa_", "afriqa_stock_", 1)
        if stock is None and stock_dir.is_dir():   # stock tasks run separately (OUTTAG=afriqa_stock)
            stock, run_dir = one(stock_dir, task), stock_dir
        if stock is not None:
            checked[lang] = {"answers_identical_pct": check_stock(comp, stock, stock_reported_f1(run_dir, task))}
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
    for d in sorted(p for p in RES.glob("afriqa_*") if not p.name.startswith("afriqa_stock_")):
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
