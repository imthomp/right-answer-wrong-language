#!/bin/bash
#SBATCH --time=8:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --job-name=niah_phaseA_rerun
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --qos=matrix
#SBATCH --array=0-4

# Phase A rerun: fine grid, English only, phase-specific --out filenames.
# Original Phase A files were overwritten by Phase B/C (all used the same _xling.json name).
# This rerun covers the 5 missing conditions; Mistral base (phaseA) already survived intact.
# Array layout (5 tasks):
#   0 = Llama base        (fine, en)
#   1 = Llama tuned       (fine, en)
#   2 = Mistral tuned     (fine, en)
#   3 = Gemma base        (fine, en — truncates to <=4k)
#   4 = Gemma tuned       (fine, en — truncates to <=4k)
# sbatch scripts/phaseA_rerun.sh

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
module load cuda/12.1.1-2gn2j4j
PY=.venv/bin/python
mkdir -p logs metrics

MODELS=(
    meta-llama/Llama-3.1-8B        # 0 base
    meta-llama/Llama-3.1-8B        # 1 tuned
    mistralai/Mistral-7B-v0.1      # 2 tuned
    google/gemma-7b                # 3 base
    google/gemma-7b                # 4 tuned
)
ADAPTERS=(
    ""
    models/llama3.1_finetuned
    models/Mistral-7B-v0.1_finetuned
    ""
    models/gemma-7b_finetuned
)
SLUGS=(
    Llama-3.1-8B_base_phaseA
    Llama-3.1-8B_tuned_phaseA
    Mistral-7B-v0.1_tuned_phaseA
    gemma-7b_base_phaseA
    gemma-7b_tuned_phaseA
)

M=${MODELS[$SLURM_ARRAY_TASK_ID]}
A=${ADAPTERS[$SLURM_ARRAY_TASK_ID]}
OUT="metrics/${SLUGS[$SLURM_ARRAY_TASK_ID]}.json"

echo "=== $M (fine, en, phaseA rerun) -> $OUT ==="
if [[ -z "$A" ]]; then
    $PY scripts/evaluate.py --model_id "$M" --langs en --needle_types factual \
        --grid fine --n_examples 10 --out "$OUT"
else
    $PY scripts/evaluate.py --model_id "$M" --adapter_path "$A" --langs en --needle_types factual \
        --grid fine --n_examples 10 --out "$OUT"
fi

echo "--- PHASE A rerun task $SLURM_ARRAY_TASK_ID ($M) DONE ---"
