"""At-scale study: how lm-evaluation-harness MLQA scores change once correct answers in the other
language count. Reads the per-sample logs in results_scale/ (never the harness's aggregate files) and
writes metrics/scale_summary.json, which analysis/generate_macros_v2.py turns into paper macros.

Groups (forward = English question, X-language context, stock score vs. the X-language span):
  forward non-Latin: ar, zh, hi      forward Latin: de, es, vi
Reverse (X-language question, English context, stock score vs. the English span): same language groups.
english_output is only meaningful for non-Latin outputs (Latin-script answers are mostly ASCII).
"""

import csv
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results_scale"
NONLATIN, LATIN = ["ar", "zh", "hi"], ["de", "es", "vi"]
XOR_NONLATIN, XOR_LATIN = ["ar", "bn", "ja", "ko", "ru", "te"], ["fi"]


def configs():
    rows = [l.rstrip("\n").split("\t") for l in open(ROOT / "scripts" / "scale_configs.tsv")
            if l.strip() and not l.startswith("#")]
    out = {}
    for r in rows:
        name, model, chat = r[0], r[1], r[2] == "1"
        family = {"meta-llama": "Llama", "Qwen": "Qwen", "google": "Gemma", "mistralai": "Mistral",
                  "microsoft": "Phi", "allenai": "OLMo", "CohereLabs": "Aya"}[model.split("/")[0]]
        size = re.search(r"(\d+(?:\.\d+)?)[Bb]", model.split("/")[1])
        base = model.endswith("-Base") or not re.search(r"(Instruct|-it$|-it-|instruct|Qwen3-\d+(\.\d+)?B$|aya)", model)
        kind = "base" if base else ("instruct, chat template" if chat else "instruct, no template")
        out[name] = {"model": model, "chat": chat, "family": family,
                     "size_b": float(size.group(1)) if size else None, "kind": kind}
    return out


def load_samples(task_dir, task):
    fs = sorted(glob.glob(str(task_dir / "*" / f"samples_{task}_*.jsonl")))
    if not fs:
        return None
    return [json.loads(l) for l in open(fs[-1])]


def answer_class(pred):
    """english: letters >80% ASCII; noletters: digits/punctuation only; other: any other script."""
    letters = [c for c in pred if c.isalpha()]
    if not letters:
        return "noletters"
    return "english" if sum(c.isascii() for c in letters) / len(letters) > 0.8 else "other"


EMPTY = defaultdict(lambda: [0, 0])   # (prefix, run) -> [empty answers, answers]
LONG = defaultdict(lambda: [0, 0])    # (prefix, run) -> [answers of >= LONG_CHARS characters, answers]
LONG_CHARS = 600                       # answers this long are verbose, not spans
GAIN_THRESH, MOVE_THRESH, TOP_K, MAX_GEN_TOKS = 10, 5, 5, 256   # reported thresholds; MAX_GEN_TOKS as run
GAIN_BY_CLASS = defaultdict(lambda: [0, 0.0])   # (prefix, run, class) -> [n, sum gain]


def summarize_run(prefix, name, langs_fwd):
    d = RES / f"{prefix}_{name}"
    per_lang = {}
    for lang in langs_fwd:
        task = f"mlqa_sa_{lang}_en" if prefix == "mlqa_sa" else f"mlqa_sa_en_{lang}"
        s = load_samples(d, task)
        if s is None:
            return None
        f1 = np.array([x["f1"] for x in s], float)
        f1sa = np.array([x["f1_sa"] for x in s], float)
        em = np.array([float(x["exact_match"]) for x in s])
        emsa = np.array([x["exact_match_sa"] for x in s], float)
        eng = np.array([x["english_output"] for x in s], float)
        gain = f1sa - f1
        preds = [(x["filtered_resps"][0] if isinstance(x["filtered_resps"][0], str) else x["filtered_resps"][0][0])
                 for x in s]
        EMPTY[(prefix, name)][0] += sum(not p.strip() for p in preds)
        EMPTY[(prefix, name)][1] += len(preds)
        LONG[(prefix, name)][0] += sum(len(p) >= LONG_CHARS for p in preds)
        LONG[(prefix, name)][1] += len(preds)
        if lang in NONLATIN:
            for x, g in zip(s, gain):
                r = x["filtered_resps"][0]
                c = answer_class(r if isinstance(r, str) else r[0])
                GAIN_BY_CLASS[(prefix, name, c)][0] += 1
                GAIN_BY_CLASS[(prefix, name, c)][1] += g
        per_lang[lang] = {
            "n": len(s), "f1": 100 * f1.mean(), "f1_sa": 100 * f1sa.mean(), "em": 100 * em.mean(),
            "em_sa": 100 * emsa.mean(), "english_output": 100 * eng.mean(),
            # the gain split by output language: credit for answers in the other language vs. the rest
            "gain_if_english": 100 * gain[eng == 1].mean() if (eng == 1).any() else None,
            "gain_if_not_english": 100 * gain[eng == 0].mean() if (eng == 0).any() else None,
        }
    return per_lang


def summarize_xor(name, trans):
    """XOR-TyDi: stock F1 vs. the English span; translation-credited F1 = max(stock, F1 of the NLLB
    translation of non-English (and all Finnish) predictions vs. the English span)."""
    from lm_eval.tasks.mlqa.utils import f1_score
    s = load_samples(RES / f"xor_rc_{name}", "xor_rc")
    if s is None or trans is None:
        return None
    by = defaultdict(lambda: {"f1": [], "f1_tr": [], "eng": [], "missing": 0})
    for x in s:
        lang = x["doc"]["lang"]
        r = x["filtered_resps"][0]
        pred = (r if isinstance(r, str) else r[0]).strip()
        golds = x["doc"]["answers"]
        f1 = float(x["f1"])
        t = trans.get(f"{lang}\t{pred}")
        needs = bool(pred) and (lang == "fi" or answer_class(pred) != "english")
        if needs and t is None:
            by[lang]["missing"] += 1
        f1_t = max(f1_score(t, g, "en") for g in golds) if (needs and t) else 0.0
        by[lang]["f1"].append(f1)
        by[lang]["f1_tr"].append(max(f1, f1_t))
        by[lang]["eng"].append(float(x["english_output"]))
    return {l: {"n": len(v["f1"]), "f1": 100 * np.mean(v["f1"]), "f1_tr": 100 * np.mean(v["f1_tr"]),
                "english_output": 100 * np.mean(v["eng"]), "untranslated": v["missing"]}
            for l, v in by.items()}


def group_mean(per_lang, langs, key):
    vals = [per_lang[l][key] for l in langs if per_lang[l][key] is not None]
    return float(np.mean(vals)) if vals else None


def main():
    cfg = configs()
    tpath = ROOT / "metrics" / "xor_translated_preds.json"
    trans = json.load(open(tpath)) if tpath.exists() else None
    runs = {}
    for name, meta in cfg.items():
        entry = dict(meta)
        for prefix in ["mlqa_sa", "mlqa_sa_rev"]:
            pl = summarize_run(prefix, name, NONLATIN + LATIN)
            if pl is None:
                continue
            for grp, langs in [("nonlatin", NONLATIN), ("latin", LATIN)]:
                entry[f"{prefix}_{grp}"] = {k: group_mean(pl, langs, k) for k in
                                            ["f1", "f1_sa", "em", "em_sa", "english_output",
                                             "gain_if_english", "gain_if_not_english"]}
            entry[f"{prefix}_per_lang"] = pl
        xl = summarize_xor(name, trans)
        if xl is not None:
            for grp, langs in [("nonlatin", XOR_NONLATIN), ("latin", XOR_LATIN)]:
                entry[f"xor_{grp}"] = {k: float(np.mean([xl[l][k] for l in langs]))
                                       for k in ["f1", "f1_tr", "english_output"]}
            entry["xor_per_lang"] = xl
            entry["xor_untranslated"] = int(sum(v["untranslated"] for v in xl.values()))
        runs[name] = entry

    summary = {"n_configs": len(cfg), "runs": runs, "rank": {}, "rank_per_model": {}}
    # one run per model: instruct models with their chat template, base models without one
    per_model = [n for n, r in runs.items() if r["chat"] or r["kind"] == "base"]
    summary["per_model_runs"] = per_model
    # robustness: one run per model, instruct models WITHOUT their chat template
    per_model_notpl = [n for n, r in runs.items() if not r["chat"]]
    summary["rank_per_model_notpl"] = {}
    for prefix in ["mlqa_sa", "mlqa_sa_rev", "xor"]:
        for grp in ["nonlatin", "latin"]:
          for which, pool, dest in [("runs", list(runs), "rank"), ("models", per_model, "rank_per_model"),
                                    ("models_notpl", per_model_notpl, "rank_per_model_notpl")]:
            key = f"{prefix}_{grp}"
            done = [n for n in pool if key in runs[n]]
            if len(done) < 5:
                continue
            f1 = np.array([runs[n][key]["f1"] for n in done])
            fair = "f1_tr" if prefix == "xor" else "f1_sa"
            sa = np.array([runs[n][key][fair] for n in done])
            r_std = stats.rankdata(-f1)
            r_sa = stats.rankdata(-sa)
            shift = r_std - r_sa
            tau = stats.kendalltau(f1, sa)[0]
            top = lambda r, k: {done[i] for i in np.argsort(r)[:k]}
            summary[dest][key] = {
                "n_runs": len(done), "kendall_tau": float(tau),
                "max_rank_rise": float(shift.max()), "max_rank_rise_run": done[int(shift.argmax())],
                "runs_moving_5plus": int((np.abs(shift) >= MOVE_THRESH).sum()),
                "share_moving_5plus": float(100 * (np.abs(shift) >= MOVE_THRESH).mean()),
                "top5_overlap": len(top(r_std, TOP_K) & top(r_sa, TOP_K)),
                "mean_gain": float((sa - f1).mean()), "max_gain": float((sa - f1).max()),
                "max_gain_run": done[int((sa - f1).argmax())],
                "runs_gain_10plus": int(((sa - f1) >= GAIN_THRESH).sum()),
            }
    def class_shares(pool):
        out = {}
        for prefix in ["mlqa_sa", "mlqa_sa_rev"]:
            d = defaultdict(lambda: [0, 0.0])
            for (p_, n_, c), (k, g) in GAIN_BY_CLASS.items():
                if p_ == prefix and n_ in pool:
                    d[c][0] += k; d[c][1] += g
            tn, tg = sum(v[0] for v in d.values()), sum(v[1] for v in d.values())
            out[prefix] = {c: {"share_of_answers": 100 * k / tn, "share_of_gain": 100 * g / tg,
                               "mean_gain": 100 * g / k} for c, (k, g) in d.items()}
        return out
    summary["gain_by_answer_class_nonlatin"] = class_shares(set(per_model))        # primary: one run per model
    summary["gain_by_answer_class_nonlatin_allruns"] = class_shares(set(runs))
    # prompts truncated by the harness (it logs "Truncating context" per request); latest log per run
    latest = {}
    for f in sorted(glob.glob(str(ROOT / "logs" / "vllm_*.out")), key=lambda x: Path(x).stat().st_mtime):
        head = open(f, errors="ignore").read(4000)
        m = re.search(r"=== vllm (\S+): (\S+) ", head)
        if m and "done." in open(f, errors="ignore").read()[-2000:]:
            latest[f"{m.group(1)}|{m.group(2)}"] = f
    summary["truncated"] = {k: sum("Truncating context" in line for line in open(f, errors="ignore"))
                            for k, f in latest.items()}
    sizes = [r["size_b"] for r in runs.values() if r["size_b"]]
    summary["definitions"] = {"gain_thresh": GAIN_THRESH, "move_thresh": MOVE_THRESH, "top_k": TOP_K,
                              "long_chars": LONG_CHARS, "max_gen_toks": MAX_GEN_TOKS,
                              "size_min_b": min(sizes), "size_max_b": max(sizes)}
    summary["empty_share"] = {f"{p}|{n}": 100 * a / b for (p, n), (a, b) in EMPTY.items() if b}
    summary["per_model_empty_max"] = max(100 * a / b for (p, n), (a, b) in EMPTY.items() if b and n in per_model)
    summary["per_model_long_max"] = max(100 * a / b for (p, n), (a, b) in LONG.items() if b and n in per_model)
    summary["long_share"] = {f"{p}|{n}": 100 * a / b for (p, n), (a, b) in LONG.items() if b}
    # per-model table for the paper appendix (generated; never hand-edited)
    fmt = lambda v: f"{v:.1f}"
    lines = [r"\begin{tabular}{ll rrr rrr rr}", r"\toprule",
             r"& & \multicolumn{3}{c}{\textbf{MLQA, En.\ question}} & \multicolumn{3}{c}{\textbf{MLQA, En.\ context}} & \multicolumn{2}{c}{\textbf{XOR-TyDi}} \\",
             r"\textbf{Model} & \textbf{Type} & Eng.\% & Harness & Either & Non-Eng.\% & Harness & Either & Harness & Either \\", r"\midrule"]
    for n in sorted(per_model, key=lambda n: (runs[n]["family"], runs[n]["size_b"] or 0, runs[n]["model"])):
        r = runs[n]
        f, b, x = r["mlqa_sa_nonlatin"], r["mlqa_sa_rev_nonlatin"], r["xor_nonlatin"]
        model = r["model"].split("/")[1].replace("_", r"\_")
        lines.append(f"{model} & {'base' if r['kind'] == 'base' else 'inst.'} & {f['english_output']:.0f} & {fmt(f['f1'])} & "
                     f"{fmt(f['f1_sa'])} & {100 - b['english_output']:.0f} & {fmt(b['f1'])} & {fmt(b['f1_sa'])} & "
                     f"{fmt(x['f1'])} & {fmt(x['f1_tr'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (ROOT / "latex" / "v2_harness_table.tex").write_text("\n".join(lines) + "\n")
    out = ROOT / "metrics" / "scale_summary.json"
    json.dump(summary, open(out, "w"), indent=1)
    print(f"wrote {out}: {sum('mlqa_sa_nonlatin' in r for r in runs.values())} forward, "
          f"{sum('mlqa_sa_rev_nonlatin' in r for r in runs.values())} reverse runs")
    for dest in ["rank", "rank_per_model"]:
        for key, r in summary[dest].items():
            print(dest, key, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()
                              if k in ("n_runs", "kendall_tau", "runs_moving_5plus", "share_moving_5plus", "top5_overlap", "mean_gain", "runs_gain_10plus")})


if __name__ == "__main__":
    main()
