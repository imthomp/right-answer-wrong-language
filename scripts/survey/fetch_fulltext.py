"""Systematic search, step 3: full texts of the abstract-screened candidates for coding.

Candidates (indices into metrics/survey/screened.json) were chosen from titles and abstracts as possibly meeting
  E1 evaluates generative language models (decoder or encoder-decoder producing text) on QA, and
  E2 has a condition where the model's answer may be in a language other than the gold answer's
     (question, passage or answer languages differ), and
  E3 scores answers automatically by lexical match (F1, EM, containment, string accuracy).
Eligibility and the outcome codes are decided on the full text (coding sheet: analysis/survey_coding.csv).
PDFs go to the scratch dir; text is extracted with pypdf to metrics/survey/fulltext/<n>.txt.
"""
import json
import time
import urllib.request
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
SCR = json.load(open(ROOT / "metrics" / "survey" / "screened.json"))
TXT = ROOT / "metrics" / "survey" / "fulltext"
CANDIDATES = [2, 9, 10, 12, 20, 24, 25, 34, 46, 47, 57, 61, 66, 67, 68, 69, 72, 76, 81, 87, 93, 94, 107, 110, 111,
              112, 113, 114, 116, 121, 129, 130]
# Second pass (audit of the 107 non-candidates, 2026-12-07): abstracts that could meet E1-E3 on a closer reading.
SECOND_PASS = [3, 30, 70, 74, 75, 101, 108, 131, 138]


def urls(r):
    out = []
    if r.get("pdf"):
        out.append(r["pdf"])
    doi = (r.get("doi") or "").replace("https://doi.org/", "")
    if doi.startswith("10.18653/v1/"):
        out.append(f"https://aclanthology.org/{doi.split('/', 2)[2]}.pdf")
    if r.get("arxiv"):
        out.append(r["arxiv"].replace("/abs/", "/pdf/"))
    if doi.lower().startswith("10.48550/arxiv."):
        out.append("https://arxiv.org/pdf/" + doi.split("arxiv.", 1)[1])
    if r.get("landing") and "arxiv.org/abs/" in r["landing"]:
        out.append(r["landing"].replace("/abs/", "/pdf/"))
    return list(dict.fromkeys(out))


def main():
    TXT.mkdir(parents=True, exist_ok=True)
    for n in CANDIDATES + SECOND_PASS:
        r, dst = SCR[n], TXT / f"{n}.txt"
        if dst.exists():
            continue
        for u in urls(r):
            try:
                req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0 (research survey)"})
                data = urllib.request.urlopen(req, timeout=60).read()
                if not data.startswith(b"%PDF"):
                    continue
                text = "\n".join((p.extract_text() or "") for p in PdfReader(BytesIO(data)).pages)
                dst.write_text(f"SOURCE {u}\nTITLE {r['title']}\n\n{text}")
                print(n, "ok", u)
                break
            except Exception as e:  # noqa: BLE001
                print(n, "fail", u, type(e).__name__)
            time.sleep(1)
        else:
            print(n, "NO FULL TEXT", r["title"][:70], urls(r))


if __name__ == "__main__":
    main()
