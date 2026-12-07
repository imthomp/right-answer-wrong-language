"""Build the prompts of Gorodissky, Sulem & Roth (*SEM 2025) with THEIR code, for a rerun of their in-context results.

Uses their released repo (NLU-BGU/Cross-Lingual-Extractive-Question-Answering-with-Unanswerable-Questions, commit 7f12aaa,
checked out at SEM_REPO) unchanged: load_data + construct_prompts from src/preprocessing/data_processing.py and
src/prompts/squad.json, few-shot (zero_shot=False), demo_variant 1, p_variant variant1, as in their README.
File X_Y holds questions in X over passages in Y; like their README (en_es -> --language1 en --language2 es) we pass
language1=X, language2=Y, so the test prompt asks for an answer in the passage's language. Their three demonstrations
always ask for English answers.
Writes SEM_OUT/prompts/<X>_<Y>.jsonl: {id, answerable, gold, prompts: {prompt_type: text}}.
"""
import json
import os
import sys
import types
from pathlib import Path

SEM_REPO = Path(os.environ.get("SEM_REPO", "/nobackup/autodelete/usr/it238/sem2025_run/repo"))
SEM_OUT = Path(os.environ.get("SEM_OUT", "/nobackup/autodelete/usr/it238/sem2025_run/out"))
PROMPT_TYPES = ["Regular-Prompt", "Hint-Prompt", "Hint-Translate-Prompt"]
LANGS = ["ar", "de", "el", "es", "hi", "ro", "ru", "th", "tr", "vi", "zh", "en"]

sys.modules.setdefault("GPUtil", types.ModuleType("GPUtil"))          # imported but unused by the prompt code
sys.path.insert(0, str(SEM_REPO / "src" / "preprocessing"))
from data_processing import construct_prompts, load_data  # noqa: E402


class _Loader:                      # construct_prompts reads raw_data.dataset (unshuffled list)
    def __init__(self, items):
        self.dataset = items


def build(x, y, prompt_dict):
    items = load_data(SEM_REPO / "datasets" / "MiXQuAD" / f"{x}_{y}-v2.0.json")
    prompts, answers = construct_prompts(prompt_dict, _Loader(items), zero_shot=False, data_type="all",
                                         prompt_variant="variant1", demo_variant="1", language1=x, language2=y)
    by_id = {it["id"]: it for it in items}
    rows = []
    for p, gold in zip(prompts, answers, strict=True):
        it = by_id[p["id"]]
        rows.append({"id": p["id"], "answerable": it["answerable"] == "yes", "gold": gold,
                     "prompts": {t: p[t] for t in PROMPT_TYPES}})
    return rows


def main():
    prompt_dict = json.load(open(SEM_REPO / "src" / "prompts" / "squad.json"))
    out = SEM_OUT / "prompts"
    out.mkdir(parents=True, exist_ok=True)
    pairs = [("en", lang) for lang in LANGS] + [(lang, "en") for lang in LANGS if lang != "en"]
    for x, y in pairs:
        rows = build(x, y, prompt_dict)
        with open(out / f"{x}_{y}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{x}_{y}: {len(rows)} items ({sum(r['answerable'] for r in rows)} answerable)")


if __name__ == "__main__":
    main()
