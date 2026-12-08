#!/bin/bash
#SBATCH --time=8:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --mem=128G
#SBATCH --job-name=niah_phaseB_qwen_rerun
#SBATCH --output=logs/%x-%j.out
#SBATCH --qos=matrix

# Phase B Qwen rerun: fixes near-zero F1 caused by raw completion prompt sent to an instruct model.
# --chat applies tokenizer.apply_chat_template() instead of the raw "Context:...\nAnswer:" format.
# sbatch scripts/phaseB_qwen_rerun.sh

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
module load cuda/12.1.1-2gn2j4j
PY=.venv/bin/python
mkdir -p logs metrics

echo "=== Qwen2.5-32B BASE (cross-lingual, coarse, chat-template fixed) ==="
$PY scripts/evaluate.py --model_id Qwen/Qwen2.5-32B-Instruct \
    --langs en ar zh hi th de es ru --needle_types factual \
    --grid coarse --n_examples 5 --question_lang en --chat \
    --out metrics/Qwen2.5-32B-Instruct_base_phaseB.json

echo "--- PHASE B Qwen rerun DONE ---"
