#!/bin/bash
#SBATCH --time=6:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --job-name=niah_phaseC
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --qos=matrix
#SBATCH --array=0-2

# Phase C (RQ3): needle-type ablation, cross-lingual.
# Do script-invariant needles (numeric, code) degrade less cross-lingually
# than script-dependent ones (named_entity, factual)?
# Restricted to 4 languages and tuned models only (base-vs-tuned already covered in B).
# Array: one task per English-centric tuned model.
# sbatch scripts/phaseC.sh

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
module load cuda/12.1.1-2gn2j4j
PY=.venv/bin/python
mkdir -p logs metrics

LANGS="en zh ar de"
NEEDLE_TYPES="factual numeric temporal named_entity code"

MODELS=(meta-llama/Llama-3.1-8B mistralai/Mistral-7B-v0.1 google/gemma-7b)
ADAPTERS=(models/llama3.1_finetuned models/Mistral-7B-v0.1_finetuned models/gemma-7b_finetuned)

M=${MODELS[$SLURM_ARRAY_TASK_ID]}
A=${ADAPTERS[$SLURM_ARRAY_TASK_ID]}

echo "=== $M TUNED (needle ablation, cross-lingual) ==="
$PY scripts/evaluate.py --model_id "$M" --adapter_path "$A" \
    --langs $LANGS --needle_types $NEEDLE_TYPES \
    --grid coarse --n_examples 10 --question_lang en

echo "--- PHASE C task $SLURM_ARRAY_TASK_ID ($M) DONE ---"
