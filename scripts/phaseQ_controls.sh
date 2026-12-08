#!/bin/bash
#SBATCH --job-name=niah-phaseQ-controls
#SBATCH --output=logs/phaseQ_controls_%A_%a.out
#SBATCH --time=2:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs,cs2
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2
#SBATCH --array=0-5

# Phase Q: controls for the output-language audit (all seeded per cell).
#   standard     — same as phaseP, but reproducible sampling
#   needle_absent — needle passage (and any passage containing the gold) removed:
#                   lenient F1 here = answering from memory, not from the haystack
#   instruct     — prompt asks for the exact span in the context's language (zero-training fix)
# cs3 excluded: its B200 GPUs are unsupported by the installed PyTorch.

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TORCHDYNAMO_DISABLE=1

MODELS=(base en_sft)
ADAPTERS=("" models/llama3.1_finetuned)
CONDS=(standard needle_absent instruct)
INSTRUCTION="Answer with the exact words copied from the context, in the same language and script as the context."

M=$(( SLURM_ARRAY_TASK_ID / 3 ))
C=$(( SLURM_ARRAY_TASK_ID % 3 ))
NAME=${MODELS[$M]}
ADAPTER=${ADAPTERS[$M]}
COND=${CONDS[$C]}

EXTRA=()
[[ -n "$ADAPTER" ]] && EXTRA+=(--adapter_path "$ADAPTER")
[[ "$COND" == needle_absent ]] && EXTRA+=(--needle_absent)
[[ "$COND" == instruct ]] && EXTRA+=(--instruction "$INSTRUCTION")

echo "=== phaseQ: $NAME / $COND ==="
.venv/bin/python scripts/evaluate.py \
    --model_id meta-llama/Llama-3.1-8B \
    "${EXTRA[@]}" \
    --langs ar zh hi th de es \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --seed_per_cell \
    --save_preds \
    --out metrics/preds_phaseQ_${NAME}_${COND}.json
echo "phaseQ $NAME $COND done."
