#!/bin/bash
#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --job-name=niah_phaseB_aya_rerun
#SBATCH --output=logs/%x-%j.out
#SBATCH --qos=matrix

# Phase B aya rerun: fixes raw completion prompt sent to a chat/instruct model.
# Original run (aya-expanse-8b_base_phaseB.json) used raw "Context:...\nAnswer:" format;
# this uses apply_chat_template for a fair comparison with Qwen.
# sbatch scripts/phaseB_aya_rerun.sh

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
module load cuda/12.1.1-2gn2j4j
PY=.venv/bin/python
mkdir -p logs metrics

echo "=== aya-expanse-8b BASE (cross-lingual, coarse, chat-template fixed) ==="
$PY scripts/evaluate.py --model_id CohereForAI/aya-expanse-8b \
    --langs en ar zh hi th de es ru --needle_types factual \
    --grid coarse --n_examples 10 --question_lang en --chat \
    --out metrics/aya-expanse-8b_base_phaseB_chat.json

echo "--- PHASE B aya rerun DONE ---"
