#!/bin/bash
#SBATCH --job-name=RW_nllb_srcfix
#SBATCH --output=logs/nllb_srcfix_%j.out
#SBATCH --time=0:55:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
# Re-translate every prediction with the src_lang fix (src/raww/translate.py, 2026-12-04). The old caches are kept as
# metrics/*_srcbug.json for comparison. Idempotent: on requeue it resumes from the partial new cache.
# Measured 2026-12-04 (m9g): v2 40,765 strings in ~19 min; XOR ~1,000 strings/min (67,855 total). Resumes on resubmit.
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for f in v2_translated_preds xor_translated_preds; do
  [[ -f metrics/${f}_srcbug.json ]] || mv metrics/$f.json metrics/${f}_srcbug.json
done
grep -q "_tokenizer.src_lang = src" src/raww/translate.py || { echo "src/raww/translate.py lacks the src_lang fix"; exit 1; }
.venv/bin/python -u analysis/translate_preds.py
.venv/bin/python -u scripts/translate_xor_preds.py
echo "TRANSLATIONS DONE"
