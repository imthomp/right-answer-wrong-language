#!/bin/bash
#SBATCH --time=8:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --job-name=niah_phaseA
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --qos=matrix
#SBATCH --array=0-5

# Phase A (RQ1): fine length x depth grid, English only, base + tuned, per model.
# Array 0-2 = base runs, 3-5 = tuned runs (one model each).
# Split so each task is a single run; Llama at fine grid needs ~6h alone.
# n_examples=10 (halved from 20) keeps each task within 8h for all models.
# sbatch scripts/phaseA.sh

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
module load cuda/12.1.1-2gn2j4j
PY=.venv/bin/python
mkdir -p logs metrics

MODELS=(meta-llama/Llama-3.1-8B google/gemma-7b mistralai/Mistral-7B-v0.1
        meta-llama/Llama-3.1-8B google/gemma-7b mistralai/Mistral-7B-v0.1)
ADAPTERS=(""                      ""                  ""
          models/llama3.1_finetuned models/gemma-7b_finetuned models/Mistral-7B-v0.1_finetuned)

M=${MODELS[$SLURM_ARRAY_TASK_ID]}
A=${ADAPTERS[$SLURM_ARRAY_TASK_ID]}

if [[ -z "$A" ]]; then
    echo "=== $M BASE (fine, en) ==="
    $PY scripts/evaluate.py --model_id "$M" --langs en --needle_types factual \
        --grid fine --n_examples 10
else
    echo "=== $M TUNED (fine, en) ==="
    $PY scripts/evaluate.py --model_id "$M" --adapter_path "$A" --langs en --needle_types factual \
        --grid fine --n_examples 10
fi

echo "--- PHASE A task $SLURM_ARRAY_TASK_ID DONE ---"
