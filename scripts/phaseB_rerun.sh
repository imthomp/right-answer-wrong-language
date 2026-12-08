#!/bin/bash
#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --job-name=niah_phaseB_rerun
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --qos=matrix
#SBATCH --array=0-3

# Phase B rerun: cross-lingual 8-lang sweep, factual needle, coarse grid.
# Original Phase B files for these 4 conditions were overwritten (by Phase A or Phase C).
# Surviving Phase B files (Llama base, Gemma base, aya, Qwen) are already intact as _phaseB.json.
# Array layout (4 tasks):
#   0 = Llama tuned      (overwritten by Phase C)
#   1 = Mistral base     (overwritten by Phase A rerun — Phase A ran after Phase B for Mistral)
#   2 = Mistral tuned    (overwritten by Phase C)
#   3 = Gemma tuned      (overwritten by Phase C)
# sbatch scripts/phaseB_rerun.sh

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
module load cuda/12.1.1-2gn2j4j
PY=.venv/bin/python
mkdir -p logs metrics

LANGS="en ar zh hi th de es ru"

MODELS=(
    meta-llama/Llama-3.1-8B        # 0 tuned
    mistralai/Mistral-7B-v0.1      # 1 base
    mistralai/Mistral-7B-v0.1      # 2 tuned
    google/gemma-7b                # 3 tuned
)
ADAPTERS=(
    models/llama3.1_finetuned
    ""
    models/Mistral-7B-v0.1_finetuned
    models/gemma-7b_finetuned
)
SLUGS=(
    Llama-3.1-8B_tuned_phaseB
    Mistral-7B-v0.1_base_phaseB
    Mistral-7B-v0.1_tuned_phaseB
    gemma-7b_tuned_phaseB
)

M=${MODELS[$SLURM_ARRAY_TASK_ID]}
A=${ADAPTERS[$SLURM_ARRAY_TASK_ID]}
OUT="metrics/${SLUGS[$SLURM_ARRAY_TASK_ID]}.json"

echo "=== $M (cross-lingual, coarse, phaseB rerun) -> $OUT ==="
if [[ -z "$A" ]]; then
    $PY scripts/evaluate.py --model_id "$M" \
        --langs $LANGS --needle_types factual \
        --grid coarse --n_examples 10 --out "$OUT"
else
    $PY scripts/evaluate.py --model_id "$M" --adapter_path "$A" \
        --langs $LANGS --needle_types factual \
        --grid coarse --n_examples 10 --out "$OUT"
fi

echo "--- PHASE B rerun task $SLURM_ARRAY_TASK_ID ($M) DONE ---"
