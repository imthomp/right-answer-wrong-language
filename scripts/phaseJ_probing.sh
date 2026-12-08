#!/bin/bash
#SBATCH --job-name=niah-phaseJ-probing
#SBATCH --output=logs/phaseJ_probing_%j.out
#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2

# Phase J: cross-lingual representational similarity probing.
# Extracts hidden states at answer-span token positions for matched XQuAD examples
# across ar, zh, hi, th. Computes mean cosine similarity between language pairs
# at each layer for 4 adapter conditions.
#
# Key question: do ar-SFT / zh-SFT increase cross-lingual similarity of span
# representations compared to base or en-SFT? If yes, the adapter is teaching
# a language-agnostic extraction procedure — the strongest mechanistic evidence
# for the "latent skill" claim.

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1

MODEL=meta-llama/Llama-3.1-8B
N=50

echo "=== Probing: base ==="
.venv/bin/python analysis/probing.py \
    --model_id $MODEL \
    --label base \
    --n_examples $N

echo "=== Probing: en_sft ==="
.venv/bin/python analysis/probing.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned \
    --label en_sft \
    --n_examples $N

echo "=== Probing: ar_sft ==="
.venv/bin/python analysis/probing.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xling_ar \
    --label ar_sft \
    --n_examples $N

echo "=== Probing: zh_sft ==="
.venv/bin/python analysis/probing.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xling_zh \
    --label zh_sft \
    --n_examples $N

echo "Phase J probing done."
