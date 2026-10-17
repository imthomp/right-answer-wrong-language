"""Romanize Hindi XQuAD from Devanagari to IAST Latin and save to data/xquad/hi_roman/."""
import os
import sys

# Must be run from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import load_from_disk
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate


def to_iast(text):
    return transliterate(text, sanscript.DEVANAGARI, sanscript.IAST)


def fix_offsets(ex):
    """Recompute answer_start offsets after romanization (character positions change)."""
    ctx = ex["context"]
    new_starts = []
    for ans_text in ex["answers"]["text"]:
        idx = ctx.find(ans_text)
        if idx == -1:
            # Fallback: try stripped comparison
            for i in range(len(ctx)):
                if ctx[i:i + len(ans_text)].strip() == ans_text.strip():
                    idx = i
                    break
        new_starts.append(max(0, idx))
    return {"answers": {"text": ex["answers"]["text"], "answer_start": new_starts}}


def romanize_example(ex):
    romanized_context = to_iast(ex["context"])
    romanized_question = to_iast(ex["question"])
    romanized_answers = [to_iast(t) for t in ex["answers"]["text"]]
    return {
        "id": ex["id"],
        "context": romanized_context,
        "question": romanized_question,
        "answers": {
            "text": romanized_answers,
            "answer_start": ex["answers"]["answer_start"],  # placeholder; fixed below
        },
    }


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    src = os.path.join(PROJECT_ROOT, "data/xquad/hi")
    dst = os.path.join(PROJECT_ROOT, "data/xquad/hi_roman")

    print(f"Loading {src} ...")
    ds = load_from_disk(src)
    print(f"  {len(ds)} examples")

    print("Romanizing Devanagari → IAST ...")
    ds = ds.map(romanize_example)

    print("Recomputing answer offsets ...")
    ds = ds.map(fix_offsets)

    print(f"Saving to {dst} ...")
    ds.save_to_disk(dst)

    # Spot-check
    ex0 = ds[0]
    print("\nSpot-check (example 0):")
    print(f"  context[:120]: {ex0['context'][:120]}")
    print(f"  question:      {ex0['question']}")
    print(f"  answer text:   {ex0['answers']['text']}")
    print(f"  answer start:  {ex0['answers']['answer_start']}")
    ans_t = ex0["answers"]["text"][0]
    ans_s = ex0["answers"]["answer_start"][0]
    found = ex0["context"][ans_s: ans_s + len(ans_t)]
    print(f"  offset check:  '{found}' == '{ans_t}' → {found == ans_t}")
    print(f"\nDone. {len(ds)} examples written to {dst}")
