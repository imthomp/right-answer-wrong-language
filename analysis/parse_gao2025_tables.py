"""Extract the published numbers we compare against from Gao et al. (2025), EMNLP, arXiv 2504.10906v2.

Input: text of their PDF (pypdf extract), path as argv[1]. Output: data/gao2025_published.json with
  per_lang: Table 7(a), 2-shot F1 on en-x, columns en-en then the 11 en-x languages;
  qwen_series: Table 5, en-en and mean en-x F1 for Qwen-2.5 base / Instruct, 1.5B-72B;
  table1: Table 1 en-en, mean en-x F1 and mean language-error rate (%).
Keys are scripts/reproduce_xmrc.py run names (<their model name>-<size>). Every value is checked against the
row text (and Table 7 en-x means against Table 5 where both exist).
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LANGS = ["en", "de", "es", "vi", "zh", "hi", "ar", "el", "ro", "ru", "th", "tr"]
ROWS = {  # their row label -> our run name
    "LLaMA-3.1-8B": "llama-3.1-base-8b", "LLaMA-3.1-70B": "llama-3.1-base-70b",
    "Mistral-V0.3-7B": "mistral-v0.3-base-7b", "Qwen-2.5-7B": "qwen-2.5-base-7b",
    "Qwen-2.5-72B": "qwen-2.5-base-72b", "DeepSeek-V2-Lite-16B": "deepseek-v2-lite-base-16b",
    "Gemma-2-9B": "gemma-2-base-9b", "LLaMA-3.1-Instruct-8B": "llama-3.1-instruct-8b",
    "LLaMA-3.1-Instruct-70B": "llama-3.1-instruct-70b", "Mistral-V0.3-Instruct-7B": "mistral-v0.3-instruct-7b",
    "Qwen-2.5-Instruct-7B": "qwen-2.5-instruct-7b", "Qwen-2.5-Instruct-72B": "qwen-2.5-instruct-72b",
    "DeepSeek-V2-Chat-Lite-16B": "deepseek-v2-lite-chat-16b", "Gemma-2-IT-9B": "gemma-2-it-9b",
}


def main():
    lines = Path(sys.argv[1]).read_text().splitlines()
    # Table 7(a) is the block of rows ending at the caption "(a).2-shot F1 scores on en-x tasks."
    end = next(i for i, l in enumerate(lines) if l.startswith("(a).2-shot F1 scores on en-x tasks"))
    start = max(i for i in range(end) if lines[i].startswith("en-en en-de"))
    per_lang = {}
    for l in lines[start + 1:end]:
        for label in sorted(ROWS, key=len, reverse=True):
            if l.startswith(label) and re.match(r"[\d.]", l[len(label):]):
                vals = [float(x) for x in l[len(label):].split()]
                assert len(vals) == 12, l
                per_lang[ROWS[label]] = dict(zip(LANGS, vals))
                break
    assert set(per_lang) == set(ROWS.values()), set(ROWS.values()) - set(per_lang)

    # Table 5: "Version Size en-en mean en-x mean x-x ..." with Base / Instruct blocks
    cap = next(i for i, l in enumerate(lines) if l.startswith("Table 5:"))
    head = max(i for i in range(cap) if lines[i].startswith("Version Size"))
    series, block = {}, None
    for l in lines[head + 1:cap]:
        if l.strip() in ("Base", "Instruct"):
            block = l.strip().lower()
            continue
        m = re.match(r"(\d+(?:\.\d)?B)\s*(.*)", l)
        if m and block:   # pypdf sometimes glues values ("76.4371.61"); each has exactly two decimals
            vals = [float(x) for x in re.findall(r"\d+\.\d\d", m.group(2))]
            assert len(vals) == 5, l
            series[f"qwen-2.5-{block}-{m.group(1).lower()}"] = {"en": vals[0], "enx_mean": vals[1]}
    assert len(series) == 12, series

    for k, v in series.items():   # consistency between their tables
        if k in per_lang:
            mean = sum(per_lang[k][l] for l in LANGS[1:]) / 11
            assert abs(mean - v["enx_mean"]) < 0.006 and per_lang[k]["en"] == v["en"], (k, mean, v)
    # Table 1: en-en, mean en-x, mean x-x, two ratios, mean language error %, mean generation error %,
    # en-en generation error %; rows sit just above the line "F1 scores Error rates" ... caption "Table 1:"
    cap1 = next(i for i, l in enumerate(lines) if l.startswith("Table 1:"))
    head1 = max(i for i in range(cap1) if lines[i].startswith("F1 scores Error rates"))
    table1 = {}
    for l in lines[head1 + 2:cap1]:
        for label in sorted(ROWS, key=len, reverse=True):
            if l.startswith(label) and re.match(r"[\d.]", l[len(label):]):
                vals = [float(x) for x in re.findall(r"\d+\.\d\d", l[len(label):])]
                assert len(vals) == 8, l
                table1[ROWS[label]] = {"en": vals[0], "enx_mean": vals[1], "lang_error_mean": vals[5]}
                break
    assert set(table1) == set(ROWS.values()), set(ROWS.values()) - set(table1)
    for k, v in table1.items():   # Table 1 agrees with Table 7(a)
        assert v["en"] == per_lang[k]["en"] and abs(v["enx_mean"] - sum(per_lang[k][l] for l in LANGS[1:]) / 11) < 0.006, k
    out = {"source": "Gao et al. 2025 (EMNLP), arXiv 2504.10906v2: Table 7(a), Table 5 and Table 1",
           "per_lang": per_lang, "qwen_series": series, "table1": table1}
    (ROOT / "data").mkdir(exist_ok=True)
    json.dump(out, open(ROOT / "data" / "gao2025_published.json", "w"), indent=1)
    print(len(per_lang), "Table 7 rows,", len(series), "Table 5 rows")


if __name__ == "__main__":
    main()
