#!/bin/bash
#SBATCH --job-name=niah-phaseI-llama-reverse
#SBATCH --output=logs/phaseI_llama_reverse_%j.out
#SBATCH --time=8:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2

# Phase I: reverse transfer test on Llama-3.1-8B.
# Trains hi-SFT and th-SFT adapters (scripts not seen during ar/zh training),
# then evaluates each on ar, zh, hi, th.
# If hi-SFT → ar and th-SFT → zh show the same cross-script generalization
# as ar-SFT → zh and zh-SFT → ar, the transfer matrix is bidirectional —
# ruling out any asymmetry due to pretraining data coverage of Arabic/Chinese.

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1
export TORCHDYNAMO_DISABLE=1
export CUDA_LAUNCH_BLOCKING=1

MODEL=meta-llama/Llama-3.1-8B
LANGS="ar zh hi th"

# --- hi-SFT ---
echo "=== Training Llama hi-SFT ==="
.venv/bin/python scripts/train.py \
    --model_id $MODEL \
    --data_langs hi \
    --epochs 3 \
    --out models/llama3.1_finetuned_xling_hi

echo "=== Evaluating Llama hi-SFT on ar zh hi th ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xling_hi \
    --langs $LANGS \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/Llama-3.1-8B_xling_sft_hi_eval_all_phaseI.json

# --- th-SFT ---
echo "=== Training Llama th-SFT ==="
.venv/bin/python scripts/train.py \
    --model_id $MODEL \
    --data_langs th \
    --epochs 3 \
    --out models/llama3.1_finetuned_xling_th

echo "=== Evaluating Llama th-SFT on ar zh hi th ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xling_th \
    --langs $LANGS \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/Llama-3.1-8B_xling_sft_th_eval_all_phaseI.json

echo "Phase I Llama reverse done."
