#!/bin/bash
#SBATCH --job-name=niah-phaseL-hi-roman
#SBATCH --output=logs/phaseL_hi_roman_%j.out
#SBATCH --time=5:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2

# Phase L (hi-roman): romanization counterfactual for niah-3.
# Train on IAST-romanized Hindi (Latin script), then evaluate on all four non-Latin test langs.
# Hypothesis: if transfer gap closes vs hi-SFT, BPE tokenization is the bottleneck.

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1
export TORCHDYNAMO_DISABLE=1
export CUDA_LAUNCH_BLOCKING=1

MODEL=meta-llama/Llama-3.1-8B

echo "=== Training hi-roman-SFT ==="
.venv/bin/python scripts/train.py \
    --model_id $MODEL \
    --data_langs hi_roman \
    --epochs 3 \
    --out models/llama3.1_finetuned_xling_hi_roman

echo "=== Evaluating hi-roman-SFT cross-lingual (ar zh hi th) ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xling_hi_roman \
    --langs ar zh hi th \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/Llama-3.1-8B_xling_sft_hi_roman_eval_all_phaseL.json

echo "=== Evaluating hi-roman-SFT in-language (original Devanagari hi) ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xling_hi_roman \
    --langs hi \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/Llama-3.1-8B_xling_sft_hi_roman_eval_hi_phaseL.json

echo "Phase L hi-roman done."
