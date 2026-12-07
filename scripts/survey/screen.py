"""Systematic search, step 2: keyword screen on title + abstract (rules fixed before reading any record).

Kept if all three hold:
  QA   question answering / QA / reading comprehension / MRC / answer extraction / RAG / retrieval-augmented
  LLM  LLM / large language model / in-context / prompting / instruction-tuned / GPT / generative / decoder / chat
  XL   cross-lingual / crosslingual / G-XLT / code-switching / mixed-language / multilingual / language mismatch /
       non-English / low-resource language
Works with no abstract are kept if their title matches QA and (LLM or XL), and marked for full-text screening.
Output: metrics/survey/screened.json (kept records with the rule that matched) and printed counts.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IN, OUT = ROOT / "metrics" / "survey" / "citations.json", ROOT / "metrics" / "survey" / "screened.json"
QA = re.compile(r"question[- ]answer|\bQA\b|reading comprehension|\bMRC\b|answer extraction|retrieval[- ]augmented|\bRAG\b", re.I)
LLM = re.compile(r"\bLLMs?\b|large language model|in[- ]context|prompt|instruction[- ]tun|\bGPT|generative|decoder|\bchat", re.I)
XL = re.compile(r"cross[- ]?lingual|G-XLT|code[- ]switch|mixed[- ]language|multilingual|language mismatch|non-English|"
                r"low[- ]resource language", re.I)


def screen(rec):
    title, abst = rec["title"] or "", rec["abstract"] or ""
    if abst:
        text = title + " " + abst
        return "abstract" if (QA.search(text) and LLM.search(text) and XL.search(text)) else None
    return "title_only" if (QA.search(title) and (LLM.search(title) or XL.search(title))) else None


def main():
    recs = json.load(open(IN))
    kept = [{**r, "screen": s} for r in recs if (s := screen(r))]
    OUT.write_text(json.dumps(kept, indent=1, ensure_ascii=False))
    print(f"{len(recs)} works; no abstract: {sum(not r['abstract'] for r in recs)}; kept {len(kept)} "
          f"({sum(k['screen'] == 'abstract' for k in kept)} by abstract, {sum(k['screen'] == 'title_only' for k in kept)} by title only)")


if __name__ == "__main__":
    main()
