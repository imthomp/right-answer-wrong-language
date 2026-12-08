#!/bin/bash
#SBATCH --job-name=niah-phaseG-crosseval
#SBATCH --output=logs/phaseG_crosseval_%j.out
#SBATCH --time=3:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2

# Cross-evaluate xling SFT adapters on the opposite language.
# Tests whether cross-lingual SFT is language-specific or generalizes.

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1

MODEL=meta-llama/Llama-3.1-8B

echo "=== ar-SFT adapter evaluated on zh ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xling_ar \
    --langs zh \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/Llama-3.1-8B_xling_sft_ar_eval_zh_phaseG.json

echo "=== zh-SFT adapter evaluated on ar ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xling_zh \
    --langs ar \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/Llama-3.1-8B_xling_sft_zh_eval_ar_phaseG.json

echo "Phase G cross-eval done."
