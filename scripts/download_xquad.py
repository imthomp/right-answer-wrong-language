"""Download XQuAD splits for the target languages and save as Arrow datasets.

Run on a login node (network available). Compute nodes run HF_HUB_OFFLINE=1
so everything must be pre-cached before job submission.

Saves each split to:
  data/xquad/{lang}/   (load_from_disk-compatible Arrow format)

Usage:
  .venv/bin/python scripts/download_xquad.py
"""

from datasets import load_dataset
from pathlib import Path

# Foregrounded: maximally distant, non-Latin script
# Contrast set: Indo-European, varied scripts
# Control: English
LANGUAGES = ["en", "ar", "zh", "hi", "th", "de", "es", "ru"]

OUT_DIR = Path("data/xquad")
OUT_DIR.mkdir(parents=True, exist_ok=True)

for lang in LANGUAGES:
    out = OUT_DIR / lang
    if out.exists():
        print(f"  {lang}: already present, skipping")
        continue
    print(f"  {lang}: downloading ...", end=" ", flush=True)
    ds = load_dataset("google-deepmind/xquad", f"xquad.{lang}", split="validation")
    ds.save_to_disk(str(out))
    print(f"{len(ds)} examples saved -> {out}")

print("\nDone. All XQuAD splits ready for offline compute jobs.")
