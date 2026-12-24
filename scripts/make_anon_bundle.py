"""Build an anonymized artifact for double-blind review (local only; uploading is a separate decision).

Contents
  code      tracked files of the current commit, minus notes/, reviews/, release/, old drafts and the
            LaTeX source (the paper is submitted separately); latex/macros_v2.json and the generated
            appendix tables are kept, since every number in the paper is traceable to them
  outputs   metrics/*.json (per-example predictions and analysis summaries)
  data      generated data only (invented-fact needles and their log, published numbers we compare to)
  harness   a slim export of the lm-evaluation-harness per-sample logs used in the paper: one JSON line
            per sample with task, doc id, prediction and the logged scores (the raw logs are 17 GB)
Identifying strings (name, institution, user name, cluster paths) are replaced, and the build fails if
any remain. Writes release/anon_bundle.tar.gz.

Usage: .venv/bin/python scripts/make_anon_bundle.py
"""
import gzip
import io
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "release" / "anon_bundle.tar.gz"
EXCLUDE = re.compile(r"^(notes/|reviews/|release/|scripts/make_anon_bundle\.py$|AGENTS\.md$|BYU_ORC_AGENTS\.md$|human_eval/annotators/MESSAGE_TO_VOLUNTEERS\.md$|latex/(?!macros_v2\.json$|v2_.*\.tex$))")
SCRUB = [(r"/nobackup/autodelete/usr/it238/hf_lmeval", "${HF_HOME_LARGE:?set HF_HOME_LARGE to a Hugging Face cache with the 32-72B models}"),
         (r"/nobackup/autodelete/usr/it238", "/path/to/scratch"),
         (r"/home/it238/projects/right-answer-wrong-language", "."),
         (r"/home/it238", "~"),
         (r"Copyright \(c\) 2026 Isaac Thompson", "Copyright (c) 2026 Anonymous Authors")]
# Code and documents: full name, user name, e-mail, institution, cluster paths. Data (dataset text and
# model outputs) contains the institution and first or last names by chance (an MLQA answer is "Brigham
# Young University"; XQuAD has "Isaac Newton"), so data files are checked for personal identifiers only.
FORBIDDEN = re.compile(r"it238|imthomp|isaacmthomp|isaac\s+(m\.?\s+)?thompson|ringger|thompson,\s*isaac|byu\.edu|\bbyu\b|brigham young|/home/|/nobackup/", re.I)
FORBIDDEN_DATA = re.compile(r"it238|imthomp|isaacmthomp|isaac\s+(m\.?\s+)?thompson|ringger|thompson,\s*isaac|/nobackup/autodelete", re.I)
TEXT_SUFFIX = {".py", ".sh", ".md", ".txt", ".json", ".jsonl", ".tsv", ".yaml", ".yml", ".tex", ".toml", ".cfg", ".lock", ""}


def scrub(text):
    for a, b in SCRUB:
        text = re.sub(a, b, text)
    return text


def add_bytes(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mtime = 0
    tar.addfile(info, io.BytesIO(data))


def main():
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
    files = [f for f in files if f and not EXCLUDE.match(f) and (ROOT / f).is_file()]
    files += [str(p.relative_to(ROOT)) for p in sorted((ROOT / "metrics").glob("*.json"))]
    files += [f"data/{n}" for n in ["synthetic_needles.json", "synthetic_needles_log.json", "gao2025_published.json"]
              if (ROOT / "data" / n).exists()]
    leaks = []
    OUT.parent.mkdir(exist_ok=True)
    with tarfile.open(OUT, "w:gz") as tar:
        for f in files:
            p = ROOT / f
            if p.suffix in TEXT_SUFFIX or p.name == "LICENSE":
                text = scrub(p.read_text(encoding="utf-8", errors="strict"))
                if (FORBIDDEN_DATA if f.startswith(("metrics/", "data/")) else FORBIDDEN).search(text):
                    leaks.append(f)
                add_bytes(tar, f"artifact/{f}", text.encode("utf-8"))
            else:
                add_bytes(tar, f"artifact/{f}", p.read_bytes())
        # slim harness export
        for run in sorted((ROOT / "results_scale").iterdir()):
            if not run.is_dir() or run.name.startswith("check_"):
                continue
            buf = io.BytesIO()
            with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
                for s in sorted(run.glob("*/samples_*.jsonl")):
                    task = re.sub(r"^samples_|_\d{4}-\d\d-\d\dT.*$", "", s.name)
                    for line in open(s, encoding="utf-8"):
                        x = json.loads(line)
                        r = x["filtered_resps"][0]
                        rec = {"task": task, "id": x["doc"].get("id"), "pred": r if isinstance(r, str) else r[0]}
                        rec.update({k: x[k] for k in ["f1", "exact_match", "f1_sa", "exact_match_sa", "english_output", "contains"] if k in x})
                        gz.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
            data = buf.getvalue()
            if FORBIDDEN_DATA.search(gzip.decompress(data).decode("utf-8")):
                leaks.append(f"results_scale_slim/{run.name}")
            add_bytes(tar, f"artifact/results_scale_slim/{run.name}.jsonl.gz", data)
    if leaks:
        OUT.unlink()
        sys.exit(f"identifying strings remain in: {leaks[:20]}")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.0f} MB, {len(files)} files + harness export)")


if __name__ == "__main__":
    main()
