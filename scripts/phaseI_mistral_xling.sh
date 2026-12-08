#!/bin/bash
#SBATCH --job-name=niah-phaseI-mistral-xling
#SBATCH --output=logs/phaseI_mistral_xling_%j.out
#SBATCH --time=8:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2

# Phase I: multi-model replication of script-general transfer on Mistral-7B-v0.1.
# Mirrors phaseI_gemma_xling.sh exactly. Mistral uses full MHA (no GQA), so
# its LoRA weight analysis is unconfounded — a clean cross-model check.

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1
export TORCHDYNAMO_DISABLE=1
export CUDA_LAUNCH_BLOCKING=1

MODEL=mistralai/Mistral-7B-v0.1
LANGS="ar zh hi th"

# --- en-SFT baseline on hi and th ---
echo "=== en-SFT baseline on hi and th ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/Mistral-7B-v0.1_finetuned \
    --langs hi th \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/Mistral-7B-v0.1_tuned_en_hi_th_phaseI.json

# --- ar-SFT ---
echo "=== Training Mistral ar-SFT ==="
.venv/bin/python scripts/train.py \
    --model_id $MODEL \
    --data_langs ar \
    --epochs 3 \
    --out models/Mistral-7B-v0.1_finetuned_xling_ar

echo "=== Evaluating Mistral ar-SFT on ar zh hi th ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/Mistral-7B-v0.1_finetuned_xling_ar \
    --langs $LANGS \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/Mistral-7B-v0.1_xling_sft_ar_eval_all_phaseI.json

# --- zh-SFT ---
echo "=== Training Mistral zh-SFT ==="
.venv/bin/python scripts/train.py \
    --model_id $MODEL \
    --data_langs zh \
    --epochs 3 \
    --out models/Mistral-7B-v0.1_finetuned_xling_zh

echo "=== Evaluating Mistral zh-SFT on ar zh hi th ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/Mistral-7B-v0.1_finetuned_xling_zh \
    --langs $LANGS \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/Mistral-7B-v0.1_xling_sft_zh_eval_all_phaseI.json

echo "Phase I Mistral done."
