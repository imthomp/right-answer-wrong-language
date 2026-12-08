"""Summarize the reproduction of Gao et al. (2025; arXiv 2504.10906) en-x xMRC under their F1 and
script-aware F1, for every model in scripts/xmrc_configs.tsv.

Inputs: metrics/xmrc_<name>-<size>[-v1].json from scripts/reproduce_xmrc.py (v2 = their test_xquad_v2.py prompt,
v1 = test_xquad_v1.py); data/gao2025_published.json (their Table 7(a) per-language F1 and Table 5
Qwen-2.5 series means; analysis/parse_gao2025_tables.py).

Template choice: their paper picks the better template per model, but their Llama-3.1-70B base scores
are matched only per language, so the primary analysis takes, for each (model, language), the template
with the higher standard F1. The per-model rule is kept as a robustness variant.

Reports en-x means (11 non-English question languages), published values, output language on non-Latin
question languages, and paragraph-clustered bootstrap CIs for post-training and scale differences.
Writes metrics/xmrc_summary.json.
"""
import json
import re
import string
import sys
import unicodedata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from reproduce_xmrc import native_f1  # noqa: E402

M = ROOT / "metrics"
X = ["de", "es", "vi", "zh", "hi", "ar", "el", "ro", "ru", "th", "tr"]
NONLATIN = ["zh", "hi", "ar", "el", "ru", "th"]
N_BOOT = 10000
CONFIGS = [l.rstrip("\n").split("\t") for l in open(ROOT / "scripts" / "xmrc_configs.tsv") if not l.startswith("#")]
MODELS = list(dict.fromkeys(f"{name}-{size}" for _, name, size, _ in CONFIGS))
PUB = json.load(open(ROOT / "data" / "gao2025_published.json"))
# (base, post-trained) pairs and size series
POST = {"llama_8b": ("llama-3.1-base-8b", "llama-3.1-instruct-8b"),
        "llama_70b": ("llama-3.1-base-70b", "llama-3.1-instruct-70b"),
        "mistral_7b": ("mistral-v0.3-base-7b", "mistral-v0.3-instruct-7b"),
        "gemma_9b": ("gemma-2-base-9b", "gemma-2-it-9b"),
        "deepseek_16b": ("deepseek-v2-lite-base-16b", "deepseek-v2-lite-chat-16b")}
QWEN_SIZES = ["1.5b", "3b", "7b", "14b", "32b", "72b"]
for s in QWEN_SIZES:
    POST[f"qwen_{s}"] = (f"qwen-2.5-base-{s}", f"qwen-2.5-instruct-{s}")


def load(model, ptag=""):
    """ptag: "-p8b" etc. for runs whose prompt was built for another size (scripts/reproduce_xmrc.py --prompt_size)."""
    runs = {}
    for v, suffix in [("v2", ""), ("v1", "-v1")]:
        f = M / f"xmrc_{model}{suffix}{ptag}.json"
        if f.exists():
            runs[v] = json.load(open(f))
    assert runs, model
    # rescore SA F1 from the stored answers with the current native scorer (Thai: newmm words)
    for run in runs.values():
        for l in X:
            rows = run["samples"][l]
            for r in rows:
                r["f1_sa"] = max(r["f1"], native_f1(r["answer"], r["x_ref"], l))
            run["per_lang"][l]["f1_sa"] = 100 * float(np.mean([r["f1_sa"] for r in rows]))
    return runs


def _cnorm(t):
    t = "".join(c for c in t.lower() if c not in string.punctuation and not unicodedata.category(c).startswith("P"))
    return " " + " ".join(re.sub(r"\b(a|an|the)\b", " ", t).split()) + " "


def contains(pred, refs):
    """Content credit insensitive to answer length and format: a normalized reference occurs in the answer."""
    p = _cnorm(pred)
    return float(any(_cnorm(r).strip() and _cnorm(r) in p for r in refs))


def native_rate(rows):
    # answers with letters that fail the English test, i.e. written in the question's language
    return 100 * float(np.mean([any(c.isalpha() for c in r["answer"]) and not r["english"] for r in rows]))


CONTENT_CAPS = ["first", 20, 10, 5]   # length caps for content credit (words, or first sentence)

LABEL = {"llama-3.1": "Llama-3.1", "mistral-v0.3": "Mistral-v0.3", "gemma-2": "Gemma-2", "qwen-2.5": "Qwen-2.5",
         "deepseek-v2-lite": "DeepSeek-V2-Lite"}


def write_table(out):
    """Appendix table: every reproduced model, published vs ours, SA F1 and question-language answers."""
    lines = [r"\begin{table}[t]", r"\centering\footnotesize\setlength{\tabcolsep}{1.6pt}", r"\begin{tabular}{ll rrrr}", r"\toprule",
             r"\textbf{Model} & \textbf{Size} & \textbf{Publ.} & \textbf{Ours} & \textbf{SA} & \textbf{Q-lang.\%} \\", r"\midrule"]
    order = sorted(out["models"], key=lambda m: (m.split("-base-")[0].split("-instruct-")[0].split("-it-")[0].split("-chat-")[0],
                                                  float(m.rsplit("-", 1)[1][:-1]), "base" not in m))
    for m in order:
        r = out["models"][m]
        fam = next(v for k, v in LABEL.items() if m.startswith(k))
        kind = "base" if "-base-" in m else "post"
        size = m.rsplit("-", 1)[1].upper()
        pub = f"{r['enx_published']:.1f}" if r["enx_published"] is not None else "--"
        lines.append(f"{fam} {kind} & {size} & {pub} & {r['enx_f1']:.1f} & {r['enx_sa']:.1f} & {r['nonlatin_native_output']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{All reproduced models of \citet{gao-etal-2025-understanding}: mean F1 over the "
              r"\XmrcNX{} non-English question languages (published, ours) and script-aware F1 (SA); Q-lang.\%: "
              r"answers in the question's language on non-Latin question languages. Post: Instruct, "
              r"IT or Chat.}", r"\label{tab:xmrc_all}", r"\end{table}"]
    (ROOT / "latex" / "v2_xmrc_table.tex").write_text("\n".join(lines) + "\n")


def main():
    en = {d["id"]: d["context"] for d in json.load(open(ROOT / "data" / "xquad_json" / "en.json"))}
    para = {c: i for i, c in enumerate(dict.fromkeys(en.values()))}
    out, per_item = {"models": {}}, {}
    for model in MODELS:
        runs = load(model)
        rec = {"templates": {}, "per_lang": {}}
        pub_l = PUB["per_lang"].get(model)
        f1s, sas, items = [], [], {}
        for l in X:
            v = max(runs, key=lambda k: runs[k]["per_lang"][l]["f1"])
            pl = runs[v]["per_lang"][l]
            rec["templates"][l] = v
            rec["per_lang"][l] = {**pl, "published": pub_l[l] if pub_l else None}
            f1s.append(pl["f1"])
            sas.append(pl["f1_sa"])
            for r in runs[v]["samples"][l]:
                items[(l, r["id"])] = (r["f1"], r["f1_sa"], contains(r["answer"], [r["ref"]]), contains(r["answer"], [r["ref"], r["x_ref"]]))
        # their stated rule: one template per model (higher mean en-x F1)
        vm = max(runs, key=lambda k: np.mean([runs[k]["per_lang"][l]["f1"] for l in X]))
        en_v = max(runs, key=lambda k: runs[k]["per_lang"]["en"]["f1"])
        pub_mean = (float(np.mean([pub_l[l] for l in X])) if pub_l
                    else PUB["qwen_series"].get(model, {}).get("enx_mean"))
        pub_en = pub_l["en"] if pub_l else PUB["qwen_series"].get(model, {}).get("en")
        rec.update({
            "enx_f1": float(np.mean(f1s)), "enx_sa": float(np.mean(sas)),
            "enx_f1_per_model": float(np.mean([runs[vm]["per_lang"][l]["f1"] for l in X])),
            "enx_sa_per_model": float(np.mean([runs[vm]["per_lang"][l]["f1_sa"] for l in X])),
            "template_per_model": vm,
            "enx_published": pub_mean, "en_en_f1": runs[en_v]["per_lang"]["en"]["f1"], "en_en_published": pub_en,
            "max_abs_diff_published": (float(max(abs(a - pub_l[l]) for a, l in zip(f1s, X))) if pub_l else None),
            "abs_diff_mean_published": (abs(float(np.mean(f1s)) - pub_mean) if pub_mean is not None else None),
            # output language only on non-Latin question languages: the ASCII test cannot tell English
            # from de/es/ro/tr (or partly vi) answers
            "nonlatin_english_output": float(np.mean([rec["per_lang"][l]["english_output"] for l in NONLATIN])),
            "nonlatin_native_output": float(np.mean([native_rate(runs[rec["templates"][l]]["samples"][l]) for l in NONLATIN])),
        })
        rec["by_template"] = {v: {"enx_f1": float(np.mean([runs[v]["per_lang"][l]["f1"] for l in X])),
                                  "nonlatin_native_output": float(np.mean([native_rate(runs[v]["samples"][l]) for l in NONLATIN]))}
                              for v in runs}
        rec["published_lang_error_mean"] = PUB.get("table1", {}).get(model, {}).get("lang_error_mean")
        rec["mean_answer_chars"] = float(np.mean([len(r["answer"]) for l in X for r in runs[rec["templates"][l]]["samples"][l]]))
        out["models"][model] = rec
        per_item[model] = items

    keys = sorted(per_item[MODELS[0]])
    for m in MODELS:
        assert sorted(per_item[m]) == keys, f"{m}: item set differs"
    cl = np.array([para[en[i]] for _, i in keys])
    ids = np.unique(cl)
    cnts = np.array([(cl == i).sum() for i in ids])
    rng = np.random.default_rng(0)
    picks = [rng.integers(0, len(ids), len(ids)) for _ in range(N_BOOT)]

    def ci_of(d):
        sums = np.array([d[cl == i].sum() for i in ids])
        boots = [sums[p].sum() / cnts[p].sum() for p in picks]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi)}

    def item_diff(a, b, j):
        return 100 * np.array([per_item[b][k][j] - per_item[a][k][j] for k in keys])   # per-item F1 is 0-1

    def contrast(a, b):
        return {met: ci_of(item_diff(a, b, j)) for met, j in [("f1", 0), ("sa", 1), ("ce", 2), ("cx", 3)]}

    out["contrasts"] = {}
    # Llama contrasts used by the paper's Llama paragraph (names kept)
    for name, a, b in [("post_8b", *POST["llama_8b"]), ("post_70b", *POST["llama_70b"]),
                       ("scale_base", "llama-3.1-base-8b", "llama-3.1-base-70b"),
                       ("scale_inst", "llama-3.1-instruct-8b", "llama-3.1-instruct-70b")]:
        out["contrasts"][name] = contrast(a, b)
    out["contrasts"]["scale_minus_post_70b"] = {
        met: ci_of(item_diff("llama-3.1-base-8b", "llama-3.1-base-70b", j)
                   - item_diff("llama-3.1-base-70b", "llama-3.1-instruct-70b", j))
        for met, j in [("f1", 0), ("sa", 1)]}
    # post-training gain for every base/post-trained pair
    out["post"] = {k: contrast(a, b) for k, (a, b) in POST.items()}
    # Qwen-2.5 size series: smallest to largest, base and Instruct
    out["qwen_scale"] = {kind: contrast(f"qwen-2.5-{kind}-{QWEN_SIZES[0]}", f"qwen-2.5-{kind}-{QWEN_SIZES[-1]}")
                         for kind in ["base", "instruct"]}
    # does the post-training gain shrink more where the base model answers in the question's language?
    from scipy.stats import spearmanr
    shrink = [out["post"][k]["f1"]["diff"] - out["post"][k]["sa"]["diff"] for k in POST]
    qlang = [out["models"][a]["nonlatin_native_output"] for a, _ in POST.values()]
    rho, p = spearmanr(qlang, shrink)
    out["post_summary"] = {"n_pairs": len(POST), "n_shrink": int(sum(x > 0 for x in shrink)),
                           "mean_f1": float(np.mean([out["post"][k]["f1"]["diff"] for k in POST])),
                           "mean_sa": float(np.mean([out["post"][k]["sa"]["diff"] for k in POST])),
                           "rho_shrink_base_qlang": float(rho), "p_shrink_base_qlang": float(p),
                           # without the Qwen-2.5-72B pair, whose Instruct model gets the wrong prompt (misspelled list entry)
                           "mean_f1_excl_qwen72": float(np.mean([out["post"][k]["f1"]["diff"] for k in POST if k != "qwen_72b"])),
                           "mean_sa_excl_qwen72": float(np.mean([out["post"][k]["sa"]["diff"] for k in POST if k != "qwen_72b"])),
                           # content credit (contains either reference), all pairs and without the misspelling pair
                           "mean_cx": float(np.mean([out["post"][k]["cx"]["diff"] for k in POST])),
                           "mean_cx_excl_qwen72": float(np.mean([out["post"][k]["cx"]["diff"] for k in POST if k != "qwen_72b"])),
                           "n_cx_positive": int(sum(out["post"][k]["cx"]["lo"] > 0 for k in POST)),
                           "n_cx_negative": int(sum(out["post"][k]["cx"]["hi"] < 0 for k in POST))}
    # robustness: their stated rule (one template per model), mean-level contrasts
    pm = lambda m, met: out["models"][m][f"enx_{met}_per_model"]
    gF = {k: pm(b, "f1") - pm(a, "f1") for k, (a, b) in POST.items()}
    gS = {k: pm(b, "sa") - pm(a, "sa") for k, (a, b) in POST.items()}
    sh = [gF[k] - gS[k] for k in POST]
    rho_pm, p_pm = spearmanr([out["models"][a]["nonlatin_native_output"] for a, _ in POST.values()], sh)
    out["per_model_variant"] = {
        "n_shrink": int(sum(x > 0 for x in sh)), "rho": float(rho_pm), "p": float(p_pm),
        "post_70b_shrink_pct": 100 * (1 - gS["llama_70b"] / gF["llama_70b"]),
        "scale_minus_post_70b_sa": (pm("llama-3.1-base-70b", "sa") - pm("llama-3.1-base-8b", "sa")) - gS["llama_70b"]}
    # E1: prompt-matched reruns. Llama-3.1-70B base with the English-answer prompt their code gives 8B models;
    # Qwen-2.5-72B-Instruct with the prompt it would get without the 'qwem' typo. Template per language as above.
    def enx(runs_, key):
        vals = []
        for l in X:
            v = max(runs_, key=lambda k: runs_[k]["per_lang"][l]["f1"])
            vals.append(runs_[v]["per_lang"][l][key])
        return float(np.mean(vals)), {l: max(runs_, key=lambda k: runs_[k]["per_lang"][l]["f1"]) for l in X}
    pm = {}
    for m, tag in [("llama-3.1-base-70b", "-p8b"), ("qwen-2.5-instruct-72b", "-p7b")]:
        try:
            r_ = load(m, tag)
        except AssertionError:
            continue
        f, tm = enx(r_, "f1")
        sa, _ = enx(r_, "f1_sa")
        items = {}
        for l in X:
            for r in r_[tm[l]]["samples"][l]:
                items[(l, r["id"])] = (r["f1"], r["f1_sa"], contains(r["answer"], [r["ref"]]), contains(r["answer"], [r["ref"], r["x_ref"]]))
        per_item[f"{m}{tag}"] = items
        pm[m] = {"enx_f1": f, "enx_sa": sa, "templates": tm,
                 "mean_answer_chars": float(np.mean([len(r["answer"]) for l in X for r in r_[tm[l]]["samples"][l]])),
                 "nonlatin_native_output": float(np.mean([native_rate(r_[tm[l]]["samples"][l]) for l in NONLATIN]))}
    out["prompt_matched"] = pm
    if "llama-3.1-base-70b" in pm:
        out["contrasts"]["post_70b_pm"] = contrast("llama-3.1-base-70b-p8b", "llama-3.1-instruct-70b")
        out["contrasts"]["scale_base_pm"] = contrast("llama-3.1-base-8b", "llama-3.1-base-70b-p8b")
        out["contrasts"]["scale_minus_post_70b_pm"] = {
            met: ci_of(item_diff("llama-3.1-base-8b", "llama-3.1-base-70b-p8b", j)
                       - item_diff("llama-3.1-base-70b-p8b", "llama-3.1-instruct-70b", j))
            for met, j in [("f1", 0), ("sa", 1), ("ce", 2), ("cx", 3)]}
    # Reverse prompt matching: every Llama-3.1 model gets the large-model prompt their code gives 70B base
    # (no English-answer instruction): 8B base with --prompt_size 70b, 70B Instruct with --force_large_prompt.
    try:
        r8, ri = load("llama-3.1-base-8b", "-p70b"), load("llama-3.1-instruct-70b", "-p70bL")
    except AssertionError:
        r8 = ri = None
    if r8 is not None:
        for key_, r_ in [("llama-3.1-base-8b-p70b", r8), ("llama-3.1-instruct-70b-p70bL", ri)]:
            f_, tm_ = enx(r_, "f1")
            items = {}
            for l in X:
                for r in r_[tm_[l]]["samples"][l]:
                    items[(l, r["id"])] = (r["f1"], r["f1_sa"], contains(r["answer"], [r["ref"]]), contains(r["answer"], [r["ref"], r["x_ref"]]))
            per_item[key_] = items
            pm[key_] = {"enx_f1": f_, "enx_sa": enx(r_, "f1_sa")[0], "templates": tm_,
                        "mean_answer_chars": float(np.mean([len(r["answer"]) for l in X for r in r_[tm_[l]]["samples"][l]])),
                        "nonlatin_native_output": float(np.mean([native_rate(r_[tm_[l]]["samples"][l]) for l in NONLATIN]))}
        out["contrasts"]["post_70b_rev"] = contrast("llama-3.1-base-70b", "llama-3.1-instruct-70b-p70bL")
        out["contrasts"]["scale_base_rev"] = contrast("llama-3.1-base-8b-p70b", "llama-3.1-base-70b")
        out["contrasts"]["scale_minus_post_70b_rev"] = {
            met: ci_of(item_diff("llama-3.1-base-8b-p70b", "llama-3.1-base-70b", j)
                       - item_diff("llama-3.1-base-70b", "llama-3.1-instruct-70b-p70bL", j))
            for met, j in [("f1", 0), ("sa", 1), ("ce", 2), ("cx", 3)]}
    # Length-capped content credit: is "scale leads under content credit" just credit for long answers?
    # Contains-either-reference, but answers longer than CAP words get no credit ("first": only the
    # first sentence or line of the answer is checked).
    if "llama-3.1-base-70b" in pm:
        def capped(r, cap):
            a = r["answer"]
            if cap == "first":
                a = re.split(r"(?<=[.!?\u3002])\s|\n", a.strip())[0]
            elif len(a.split()) > cap:
                return 0.0
            return contains(a, [r["ref"], r["x_ref"]])

        def samples_of(m, tag=""):
            r_ = load(m, tag)
            d = {}
            for l in X:
                v = max(r_, key=lambda k: r_[k]["per_lang"][l]["f1"])
                d.update({(l, r["id"]): r for r in r_[v]["samples"][l]})
            return d
        sm = {"b8": samples_of("llama-3.1-base-8b"), "b70": samples_of("llama-3.1-base-70b", "-p8b"),
              "i70": samples_of("llama-3.1-instruct-70b")}
        out["content_caps"] = {}
        for cap in CONTENT_CAPS:
            v = {k: 100 * np.array([capped(sm[k][key], cap) for key in keys]) for k in sm}
            out["content_caps"][str(cap)] = {"scale": ci_of(v["b70"] - v["b8"]), "post": ci_of(v["i70"] - v["b70"]),
                                             "scale_minus_post": ci_of((v["b70"] - v["b8"]) - (v["i70"] - v["b70"]))}
    if "qwen-2.5-instruct-72b" in pm:
        out["contrasts"]["post_qwen72_pm"] = contrast("qwen-2.5-base-72b", "qwen-2.5-instruct-72b-p7b")
    # M1 robustness: the matched-prompt Llama contrasts under other template-choice rules
    #   f1    best template per language by span F1 (primary, as their published scores require)
    #   sa    best per language by SA F1;  v1  v1 for both base models;  model  one template per model
    if "llama-3.1-base-70b" in pm:
        rr = {"llama-3.1-base-8b": load("llama-3.1-base-8b"), "llama-3.1-base-70b-p8b": load("llama-3.1-base-70b", "-p8b"),
              "llama-3.1-instruct-70b": load("llama-3.1-instruct-70b")}

        def pick(runs_, rule, is_base):
            if rule == "v1" and is_base:
                return {l: "v1" for l in X}
            if rule == "model":
                v = max(runs_, key=lambda k: np.mean([runs_[k]["per_lang"][l]["f1"] for l in X]))
                return {l: v for l in X}
            key = "f1_sa" if rule == "sa" else "f1"
            return {l: max(runs_, key=lambda k: runs_[k]["per_lang"][l][key]) for l in X}

        rules = {}
        for rule in ["f1", "sa", "v1", "model"]:
            m_ = {}
            for name, runs_ in rr.items():
                t = pick(runs_, rule, "base" in name)
                m_[name] = {"f1": float(np.mean([runs_[t[l]]["per_lang"][l]["f1"] for l in X])),
                            "sa": float(np.mean([runs_[t[l]]["per_lang"][l]["f1_sa"] for l in X])),
                            "native": float(np.mean([native_rate(runs_[t[l]]["samples"][l]) for l in NONLATIN])),
                            "cx": 100 * float(np.mean([np.mean([contains(r["answer"], [r["ref"], r["x_ref"]])
                                                                for r in runs_[t[l]]["samples"][l]]) for l in X]))}
            rules[rule] = {"scale_sa": m_["llama-3.1-base-70b-p8b"]["sa"] - m_["llama-3.1-base-8b"]["sa"],
                           "post_sa": m_["llama-3.1-instruct-70b"]["sa"] - m_["llama-3.1-base-70b-p8b"]["sa"],
                           "native_70b": m_["llama-3.1-base-70b-p8b"]["native"], "native_8b": m_["llama-3.1-base-8b"]["native"],
                           "scale_cx": m_["llama-3.1-base-70b-p8b"]["cx"] - m_["llama-3.1-base-8b"]["cx"],
                           "post_cx": m_["llama-3.1-instruct-70b"]["cx"] - m_["llama-3.1-base-70b-p8b"]["cx"]}
        out["template_rules"] = rules
        # the same template rules for the reverse matching (no English instruction for any model)
        try:
            rv = {"b8": load("llama-3.1-base-8b", "-p70b"), "b70": load("llama-3.1-base-70b"),
                  "i70": load("llama-3.1-instruct-70b", "-p70bL")}
        except AssertionError:
            rv = None
        if rv is not None:
            rules_rev = {}
            for rule in ["f1", "sa", "v1", "model"]:
                m_ = {}
                for name, runs_ in rv.items():
                    t = pick(runs_, rule, name != "i70")
                    m_[name] = {met: float(np.mean([runs_[t[l]]["per_lang"][l][key] for l in X])) for met, key in [("f1", "f1"), ("sa", "f1_sa")]}
                    m_[name]["cx"] = 100 * float(np.mean([np.mean([contains(r["answer"], [r["ref"], r["x_ref"]])
                                                                   for r in runs_[t[l]]["samples"][l]]) for l in X]))
                rules_rev[rule] = {f"{c}_{met}": v for met in ["f1", "sa", "cx"] for c, v in
                                   [("scale", m_["b70"][met] - m_["b8"][met]), ("post", m_["i70"][met] - m_["b70"][met])]}
            out["template_rules_rev"] = rules_rev
    # M2: what goes wrong for Qwen-2.5-72B-Instruct under their large-model prompt
    def fmt_stats(runs_, tm):
        rows = [r for l in X for r in runs_[tm[l]]["samples"][l]]
        return {"no_answer_line_pct": 100 * float(np.mean(["Answer:" not in r["raw"] for r in rows])),
                "mean_answer_chars": float(np.mean([len(r["answer"]) for r in rows]))}
    q_their = load("qwen-2.5-instruct-72b")
    out["qwen72_format"] = {"their_prompt": fmt_stats(q_their, out["models"]["qwen-2.5-instruct-72b"]["templates"])}
    if "qwen-2.5-instruct-72b" in pm:
        out["qwen72_format"]["matched_prompt"] = fmt_stats(load("qwen-2.5-instruct-72b", "-p7b"), pm["qwen-2.5-instruct-72b"]["templates"])
    out["n_models"] = len(MODELS)
    out["max_abs_diff_mean_published"] = max(r["abs_diff_mean_published"] for r in out["models"].values())
    out["max_abs_diff_lang_published"] = max(r["max_abs_diff_published"] for r in out["models"].values()
                                             if r["max_abs_diff_published"] is not None)
    write_table(out)
    out["n_items_per_lang"] = len(keys) // len(X)
    out["n_question_langs"] = len(X)
    out["n_paragraphs"] = int(len(ids))
    json.dump(out, open(M / "xmrc_summary.json", "w"), indent=1)

    for m, r in out["models"].items():
        mx = f"{r['max_abs_diff_published']:.2f}" if r["max_abs_diff_published"] is not None else "  - "
        pub = f"{r['enx_published']:.2f}" if r["enx_published"] is not None else "  -  "
        print(f"{m:28s} F1 {r['enx_f1']:6.2f} pub {pub} max|d| {mx}  SA {r['enx_sa']:6.2f}  "
              f"Q-lang {r['nonlatin_native_output']:5.1f}%  [{''.join(v[-1] for v in r['templates'].values())}]")
    for k, r in out["post"].items():
        print("post", k, {m: f"{v['diff']:+.1f} [{v['lo']:+.1f}, {v['hi']:+.1f}]" for m, v in r.items()})
    for k, r in out["qwen_scale"].items():
        print("qwen scale", k, {m: f"{v['diff']:+.1f} [{v['lo']:+.1f}, {v['hi']:+.1f}]" for m, v in r.items()})


if __name__ == "__main__":
    main()
