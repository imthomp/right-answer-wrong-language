"""Download TyDiQA GoldP and convert to XQuAD-compatible format.

TyDiQA covers Bengali (bn) and Korean (ko) — non-Latin scripts not in XQuAD.
Converts to the same HuggingFace Dataset schema as data/xquad/{lang}/ so that
the existing src/raww/haystack.py, scripts/evaluate.py, and scripts/train.py work unchanged.

Run this on the LOGIN NODE (needs internet). Compute nodes have HF_HUB_OFFLINE=1.

Usage
-----
python scripts/download_tydi.py
"""

import os
from datasets import load_dataset, Dataset


TARGET_LANGS = {
    "bn": "bengali",   # Bangla script
    "ko": "korean",    # Hangul
}

OUT_BASE = "data/xquad"


def convert_tydi_to_xquad(tydi_ds, lang_key):
    """Convert TyDiQA GoldP examples to XQuAD schema.

    XQuAD schema: {id, title, context, question, answers: {text: [...], answer_start: [...]}}
    TyDiQA GoldP schema is nearly identical; we just normalise field names.
    """
    records = []
    for ex in tydi_ds:
        # TyDiQA uses 'passage_answer_candidate_index' for no-answer; skip unanswerable.
        if not ex.get("answers") or len(ex["answers"]["text"]) == 0:
            continue
        records.append({
            "id":       ex["id"],
            "title":    ex.get("title", ""),
            "context":  ex["context"],
            "question": ex["question"],
            "answers": {
                "text":         ex["answers"]["text"],
                "answer_start": ex["answers"]["answer_start"],
            },
        })
    return Dataset.from_list(records)


def main():
    print("Downloading TyDiQA GoldP ...")
    # primary_task = the GoldP passage-answer task (same structure as SQuAD)
    tydi = load_dataset("tydiqa", "secondary_task", trust_remote_code=True)

    for lang_code, lang_name in TARGET_LANGS.items():
        out_path = os.path.join(OUT_BASE, lang_code)
        if os.path.isdir(out_path):
            print(f"  {lang_code}: already exists at {out_path}, skipping.")
            continue

        print(f"  Converting {lang_name} ({lang_code}) ...")
        # TyDiQA secondary_task splits: train/validation. Use validation (like XQuAD).
        val_examples = [ex for ex in tydi["validation"] if ex["id"].startswith(lang_name)]
        if not val_examples:
            # Fallback: try filtering by language field if present
            val_examples = [ex for ex in tydi["validation"]
                            if ex.get("language", "").lower() == lang_name]

        if not val_examples:
            print(f"  WARNING: no {lang_name} examples found in validation split.")
            print(f"  Available ids prefix: {set(ex['id'].split('-')[0] for ex in list(tydi['validation'])[:20])}")
            continue

        ds = convert_tydi_to_xquad(val_examples, lang_code)
        os.makedirs(out_path, exist_ok=True)
        ds.save_to_disk(out_path)
        print(f"  Saved {len(ds)} examples -> {out_path}")

    print("\nDone. Bengali and Korean data ready for NIAH evaluation.")
    print("Now you can run phaseK_more_scripts.sh to train bn-SFT/ko-SFT and evaluate NIAH.")


if __name__ == "__main__":
    main()
