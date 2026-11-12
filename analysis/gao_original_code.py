"""Verification of the Gao et al. (2025) reproduction with their own released code.

Their repository (github.com/NJUNLP/Cross-Lingual-Context-Retrieval) was cloned into GAO_RUN/repo and its
test_xquad_{v1,v2}.py run UNMODIFIED (2-shot, English context, all 12 question languages; job script
GAO_RUN/run_gao.sh) on Llama-3.1-8B base (v1, v2), Llama-3.1-70B base, Llama-3.1-70B-Instruct and
Qwen-2.5-72B-Instruct (v2). This script scores those logs with THEIR eval_xquad.py and xquad_lang_detect.py
and compares them with our reimplementation (metrics/xmrc_*.json):
  - per-language F1, theirs vs. ours (same model and template)
  - whether their prompt contains the English-answer instruction, per run
  - their language-error rate for Llama-3.1-8B base under v1 and v2 vs. the published rate
Writes metrics/gao_original_code.json.

Usage: .venv/bin/python analysis/gao_original_code.py [GAO_RUN]
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GAO_RUN = Path(sys.argv[1] if len(sys.argv) > 1 else "/nobackup/autodelete/usr/it238/gao2025_run")
REPO = GAO_RUN / "repo"
LANGS = ["en", "de", "es", "vi", "zh", "hi", "ar", "el", "ro", "ru", "th", "tr"]
RUNS = [("llama-3.1-base-8b", "v1", "xmrc_llama-3.1-base-8b-v1.json"),
        ("llama-3.1-base-8b", "v2", "xmrc_llama-3.1-base-8b.json"),
        ("llama-3.1-base-70b", "v2", "xmrc_llama-3.1-base-70b.json"),
        ("llama-3.1-instruct-70b", "v2", "xmrc_llama-3.1-instruct-70b.json"),
        ("qwen-2.5-instruct-72b", "v2", "xmrc_qwen-2.5-instruct-72b.json")]
INSTRUCTION = "in English without extra output"


def their_f1(log):
    out = subprocess.run([sys.executable, "-I", "eval_xquad.py", str(log)], cwd=REPO, capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])["f1"]


def their_lang_error(lang, log):
    out = subprocess.run([sys.executable, "-I", "xquad_lang_detect.py", "en", lang, str(log)], cwd=REPO,
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])["Language_Error_Rate"]


def main():
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    out = {"repo_commit": commit, "runs": {}}
    for key, v, ours_f in RUNS:
        ours = json.load(open(ROOT / "metrics" / ours_f))["per_lang"]
        per = {}
        instr = set()
        for l in LANGS:
            log = REPO / f"xquad_logs_{v}" / "2-shot" / f"en-{l}" / f"{key}.log"
            text = log.read_text(encoding="utf-8")
            assert "Final score" in text, f"{log} incomplete"
            instr.add(INSTRUCTION in text)
            per[l] = {"theirs": their_f1(log), "ours": ours[l]["f1"], "items": text.count("Score: ")}
        assert len(instr) == 1, f"{key} {v}: instruction differs across languages"
        xl = [l for l in LANGS if l != "en"]
        out["runs"][f"{key}-{v}"] = {
            "english_instruction": instr.pop(), "items_per_lang": sorted({p["items"] for p in per.values()}),
            "enx_f1_theirs": sum(per[l]["theirs"] for l in xl) / len(xl),
            "enx_f1_ours": sum(per[l]["ours"] for l in xl) / len(xl),
            "max_abs_lang_diff": max(abs(p["theirs"] - p["ours"]) for p in per.values()), "per_lang": per}
    out["lang_error_8b"] = {}
    for v in ["v1", "v2"]:
        rates = [their_lang_error(l, REPO / f"xquad_logs_{v}" / "2-shot" / f"en-{l}" / "llama-3.1-base-8b.log")
                 for l in LANGS if l != "en"]
        out["lang_error_8b"][v] = sum(rates) / len(rates)
    json.dump(out, open(ROOT / "metrics" / "gao_original_code.json", "w"), indent=1)
    print(json.dumps({k: ({r: {kk: vv for kk, vv in d.items() if kk != "per_lang"} for r, d in v.items()} if k == "runs" else v)
                      for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
