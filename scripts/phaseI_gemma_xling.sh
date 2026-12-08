#!/bin/bash
#SBATCH --job-name=niah-phaseI-gemma-xling
#SBATCH --output=logs/phaseI_gemma_xling_%j.out
#SBATCH --time=8:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2

# Phase I: multi-model replication of script-general transfer on Gemma-7B.
# Trains ar-SFT and zh-SFT adapters, then evaluates each on ar, zh, hi, th
# (factual, coarse grid). Also runs en-SFT baseline on hi and th for comparison.
# If zh-SFT → ar ≈ ar-SFT → ar on Gemma (as on Llama), the finding is cross-model.

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1
export TORCHDYNAMO_DISABLE=1
export CUDA_LAUNCH_BLOCKING=1

MODEL=google/gemma-7b
LANGS="ar zh hi th"

# --- en-SFT baseline on hi and th (needed for comparison) ---
echo "=== en-SFT baseline on hi and th ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/gemma-7b_finetuned \
    --langs hi th \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/gemma-7b_tuned_en_hi_th_phaseI.json

# --- ar-SFT ---
echo "=== Training Gemma ar-SFT ==="
.venv/bin/python scripts/train.py \
    --model_id $MODEL \
    --data_langs ar \
    --epochs 3 \
    --out models/gemma-7b_finetuned_xling_ar

echo "=== Evaluating Gemma ar-SFT on ar zh hi th ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/gemma-7b_finetuned_xling_ar \
    --langs $LANGS \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/gemma-7b_xling_sft_ar_eval_all_phaseI.json

# --- zh-SFT ---
echo "=== Training Gemma zh-SFT ==="
.venv/bin/python scripts/train.py \
    --model_id $MODEL \
    --data_langs zh \
    --epochs 3 \
    --out models/gemma-7b_finetuned_xling_zh

echo "=== Evaluating Gemma zh-SFT on ar zh hi th ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/gemma-7b_finetuned_xling_zh \
    --langs $LANGS \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/gemma-7b_xling_sft_zh_eval_all_phaseI.json

echo "Phase I Gemma done."
