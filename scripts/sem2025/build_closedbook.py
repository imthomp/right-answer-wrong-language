"""Closed-book control for the *SEM 2025 rerun: the Regular prompt (built by build_prompts.py with their code) with
the TEST passage removed and the demonstrations left as they are. Answers that still earn credit come from what the
model recalls (XQuAD is translated SQuAD, which models may have seen), not from reading.

Reads SEM_OUT/prompts/<pair>.jsonl (answerable items only) and writes SEM_CB/prompts/<pair>.jsonl with one prompt
type, "Closed-Book". Generate with: SEM_OUT=$SEM_CB generate.py MODEL NAME --types Closed-Book
"""
import json
import os
from pathlib import Path

SEM_OUT = Path(os.environ.get("SEM_OUT", "/nobackup/autodelete/usr/it238/sem2025_run/out"))
SEM_CB = Path(os.environ.get("SEM_CB", "/nobackup/autodelete/usr/it238/sem2025_run/out_cb"))


def closed_book(prompt):
    """Blank the last passage (the test item's); everything before it, demonstrations included, is unchanged."""
    i = prompt.rindex("\nPassage: ")
    j = prompt.index("\nQuestion: ", i)
    return prompt[:i] + "\nPassage: (no passage)" + prompt[j:]


def main():
    (SEM_CB / "prompts").mkdir(parents=True, exist_ok=True)
    for f in sorted((SEM_OUT / "prompts").glob("*.jsonl")):
        rows = [json.loads(line) for line in open(f)]
        with open(SEM_CB / "prompts" / f.name, "w") as g:
            for r in rows:
                if r["answerable"]:
                    g.write(json.dumps({**r, "prompts": {"Closed-Book": closed_book(r["prompts"]["Regular-Prompt"])}},
                                       ensure_ascii=False) + "\n")
        print(f.stem, sum(r["answerable"] for r in rows))


if __name__ == "__main__":
    main()
