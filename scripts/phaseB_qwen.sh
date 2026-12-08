#!/bin/bash
#SBATCH --time=8:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --mem=128G
#SBATCH --job-name=niah_phaseB_qwen
#SBATCH --output=logs/%x-%j.out
#SBATCH --qos=matrix

# Phase B — Qwen2.5-32B base only.
# 4 GPUs / 128G to fit the 32B model in 4-bit; coarse grid, 5 examples (fewer due to slower inference).
# sbatch scripts/phaseB_qwen.sh

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
module load cuda/12.1.1-2gn2j4j
PY=.venv/bin/python
mkdir -p logs metrics

echo "=== Qwen2.5-32B BASE (cross-lingual, coarse) ==="
$PY scripts/evaluate.py --model_id Qwen/Qwen2.5-32B-Instruct \
    --langs en ar zh hi th de es ru --needle_types factual \
    --grid coarse --n_examples 5 --question_lang en

echo "--- PHASE B Qwen DONE ---"
