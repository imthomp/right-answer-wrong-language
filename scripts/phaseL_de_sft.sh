#!/bin/bash
#SBATCH --job-name=niah-phaseL-de-sft
#SBATCH --output=logs/phaseL_de_sft_%j.out
#SBATCH --time=5:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2

# Phase L (de-SFT): trivial-truth control for the QK/VO script-specificity claim.
# Train on German (Latin script), then evaluate on all four non-Latin test langs.
# Hypothesis: de-SFT QK share ~= en-SFT (~0.34), not ~0.38-0.39 like non-Latin adapters.

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1
export TORCHDYNAMO_DISABLE=1
export CUDA_LAUNCH_BLOCKING=1

MODEL=meta-llama/Llama-3.1-8B

echo "=== Training de-SFT ==="
.venv/bin/python scripts/train.py \
    --model_id $MODEL \
    --data_langs de \
    --epochs 3 \
    --out models/llama3.1_finetuned_xling_de

echo "=== Evaluating de-SFT in-language ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xling_de \
    --langs de \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/Llama-3.1-8B_xling_sft_de_eval_de_phaseL.json

echo "=== Evaluating de-SFT cross-lingual (ar zh hi th) ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xling_de \
    --langs ar zh hi th \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/Llama-3.1-8B_xling_sft_de_eval_all_phaseL.json

echo "Phase L de-SFT done."
