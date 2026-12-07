"""Systematic search, step 1: papers (2023+) citing the cross-lingual QA benchmarks, from the OpenAlex API
(Semantic Scholar's keyless pool was rate-limited on 2026-12-07).

Seeds: MLQA (Lewis et al. 2020, W2980404057), XQuAD (Artetxe et al. 2020, W2982180741), XOR QA (Asai et al. 2021,
W3169937871), resolved from their ACL Anthology DOIs.
Output: metrics/survey/citations.json, one record per citing work: OpenAlex id, title, abstract (rebuilt from the
inverted index), year, venue, DOI, landing/PDF URLs and which seeds it cites. Only public ids are sent; no key, no email.
"""
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "metrics" / "survey" / "citations.json"
SEEDS = {"MLQA": "W2980404057", "XQuAD": "W2982180741", "XOR-QA": "W3169937871"}
MIN_YEAR = 2023
SELECT = "id,display_name,publication_year,doi,primary_location,abstract_inverted_index,type,ids"


def get(url, tries=8):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-survey"}), timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(5 * (k + 1))
                continue
            raise
    raise RuntimeError(f"gave up: {url}")


def abstract(inv):
    if not inv:
        return ""
    pos = sorted((i, w) for w, idx in inv.items() for i in idx)
    return " ".join(w for _, w in pos)


def main():
    papers = {}
    for seed, wid in SEEDS.items():
        page, n = 1, 0
        while True:   # page-number paging (cursor paging needs an API key)
            d = get(f"https://api.openalex.org/works?filter=cites:{wid},publication_year:%3E{MIN_YEAR - 1}"
                    f"&select={SELECT}&per-page=200&page={page}")
            if not d["results"]:
                break
            for w in d["results"]:
                loc = w.get("primary_location") or {}
                rec = papers.setdefault(w["id"], {
                    "id": w["id"], "title": w["display_name"], "year": w["publication_year"], "doi": w.get("doi"),
                    "type": w.get("type"), "arxiv": (w.get("ids") or {}).get("arxiv"),
                    "venue": ((loc.get("source") or {}).get("display_name")), "landing": loc.get("landing_page_url"),
                    "pdf": loc.get("pdf_url"), "abstract": abstract(w.get("abstract_inverted_index")), "cites": []})
                rec["cites"].append(seed)
                n += 1
            page += 1
            time.sleep(0.3)
        print(seed, "citing works since", MIN_YEAR, ":", n)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(sorted(papers.values(), key=lambda p: p["id"]), indent=1, ensure_ascii=False))
    print("unique:", len(papers), "->", OUT)


if __name__ == "__main__":
    main()
