#!/bin/bash
#SBATCH --job-name=niah-phaseG-combined
#SBATCH --output=logs/phaseG_combined_%j.out
#SBATCH --time=3:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2

# Cross-lingual SFT adapter + extract_then_translate pipeline.
# Completes the 2x2 mitigation table (SFT type x translation).

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1

MODEL=meta-llama/Llama-3.1-8B

echo "=== ar-SFT + extract_then_translate on ar ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xling_ar \
    --langs ar \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --pipeline extract_then_translate \
    --out metrics/Llama-3.1-8B_xling_sft_ar_phaseG_pipeline.json

echo "=== zh-SFT + extract_then_translate on zh ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xling_zh \
    --langs zh \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --pipeline extract_then_translate \
    --out metrics/Llama-3.1-8B_xling_sft_zh_phaseG_pipeline.json

echo "Phase G combined mitigation done."
