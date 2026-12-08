#!/bin/bash
#SBATCH --time=3:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --job-name=niah_phaseD_preds
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --qos=matrix
#SBATCH --array=0-1

# Phase D: per-example predictions for failure mode taxonomy.
# Task 0 — aya temporal+named_entity on zh: confirms language-switching hypothesis
#   (aya sees English needle in Chinese haystack, may respond in Chinese, failing F1 match).
# Task 1 — Llama tuned factual on zh+ar: characterises failure modes
#   (wrong span? empty? English transliteration? hallucination?).
# Single depth (50%) and length (4000) to get clean per-example data; 30 examples each.
# sbatch scripts/phaseD_preds.sh

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
module load cuda/12.1.1-2gn2j4j
PY=.venv/bin/python
mkdir -p logs metrics

if [[ $SLURM_ARRAY_TASK_ID -eq 0 ]]; then
    echo "=== aya: temporal+named_entity, zh, language-switching check ==="
    $PY scripts/evaluate.py --model_id CohereForAI/aya-expanse-8b \
        --langs zh --needle_types temporal named_entity \
        --grid smoke --n_examples 30 --question_lang en --chat --save_preds \
        --out metrics/preds_aya_templates_zh.json
    echo "--- PHASE D task 0 DONE ---"
else
    echo "=== Llama tuned: factual, zh+ar, failure modes ==="
    $PY scripts/evaluate.py --model_id meta-llama/Llama-3.1-8B \
        --adapter_path models/llama3.1_finetuned \
        --langs zh ar --needle_types factual \
        --grid smoke --n_examples 30 --question_lang en --save_preds \
        --out metrics/preds_llama_tuned_factual_xling.json
    echo "--- PHASE D task 1 DONE ---"
fi
