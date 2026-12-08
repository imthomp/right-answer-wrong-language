#!/bin/bash
#SBATCH --job-name=niah-phaseH-scripttransfer
#SBATCH --output=logs/phaseH_scripttransfer_%j.out
#SBATCH --time=3:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2

# Phase H: script-general transfer test.
# Evaluate ar-SFT and zh-SFT adapters on Hindi (Devanagari) and Thai (Thai script).
# These are unseen scripts -- if adapters trained on Arabic/Chinese help here,
# the skill is script-general, not language-pair-specific.

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1

MODEL=meta-llama/Llama-3.1-8B

echo "=== ar-SFT on hi ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xling_ar \
    --langs hi \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/Llama-3.1-8B_xling_sft_ar_eval_hi_phaseH.json

echo "=== ar-SFT on th ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xling_ar \
    --langs th \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/Llama-3.1-8B_xling_sft_ar_eval_th_phaseH.json

echo "=== zh-SFT on hi ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xling_zh \
    --langs hi \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/Llama-3.1-8B_xling_sft_zh_eval_hi_phaseH.json

echo "=== zh-SFT on th ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xling_zh \
    --langs th \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/Llama-3.1-8B_xling_sft_zh_eval_th_phaseH.json

echo "=== English-SFT baseline on hi and th (for comparison) ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned \
    --langs hi th \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/Llama-3.1-8B_tuned_hi_th_phaseH.json

echo "Phase H script-transfer done."
