#!/bin/bash
#SBATCH --job-name=niah-phaseY-cf
#SBATCH --output=logs/phaseY_cf_%A_%a.out
#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs,cs2
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2
#SBATCH --array=0-1

# Phase Y: counterfactual-needle control (persona review: memory vs reading).
# Numeric answers swapped in the needle; original-number paragraphs removed from distractors.
# Llama-3.1-8B base and en-SFT, 2k tokens, depths 0/50/100, six languages, original + counterfactual.

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TORCHDYNAMO_DISABLE=1

MODELS=(base en_sft)
ADAPTERS=("" models/llama3.1_finetuned)
NAME=${MODELS[$SLURM_ARRAY_TASK_ID]}
ADAPTER=${ADAPTERS[$SLURM_ARRAY_TASK_ID]}
EXTRA=()
[[ -n "$ADAPTER" ]] && EXTRA+=(--adapter_path "$ADAPTER")

echo "=== phaseY counterfactual: $NAME ==="
.venv/bin/python scripts/evaluate_counterfactual.py \
    --model_id meta-llama/Llama-3.1-8B \
    "${EXTRA[@]}" \
    --out metrics/preds_phaseY_cf_${NAME}.json
echo "phaseY $NAME done."
