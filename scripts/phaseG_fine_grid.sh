#!/bin/bash
#SBATCH --job-name=niah-phaseG-finegrid
#SBATCH --output=logs/phaseG_finegrid_%j.out
#SBATCH --time=6:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2

# Fine grid (6x11) for cross-lingual SFT adapters, in-language.
# Tests whether zh-SFT's near-aya performance holds across depth positions.

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1

MODEL=meta-llama/Llama-3.1-8B

echo "=== ar-SFT fine grid on ar ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xling_ar \
    --langs ar \
    --needle_types factual \
    --grid fine \
    --n_examples 10 \
    --out metrics/Llama-3.1-8B_xling_sft_ar_finegrid_phaseG.json

echo "=== zh-SFT fine grid on zh ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xling_zh \
    --langs zh \
    --needle_types factual \
    --grid fine \
    --n_examples 10 \
    --out metrics/Llama-3.1-8B_xling_sft_zh_finegrid_phaseG.json

echo "Phase G fine grid done."
