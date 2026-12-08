#!/bin/bash
#SBATCH --job-name=niah-phaseJ-probe
#SBATCH --output=logs/phaseJ_probe_%a_%j.out
#SBATCH --array=0-3
#SBATCH --time=1:30:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2

# Cross-lingual representational similarity probing.
# Each array task runs one adapter condition. All four run in parallel.
# Array 0=base, 1=en_sft, 2=ar_sft, 3=zh_sft.

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1

MODEL=meta-llama/Llama-3.1-8B
ADAPTERS=("" "models/llama3.1_finetuned" "models/llama3.1_finetuned_xling_ar" "models/llama3.1_finetuned_xling_zh")
LABELS=("base" "en_sft" "ar_sft" "zh_sft")

ADAPTER=${ADAPTERS[$SLURM_ARRAY_TASK_ID]}
LABEL=${LABELS[$SLURM_ARRAY_TASK_ID]}

echo "=== Probing: ${LABEL} ==="

if [ -z "$ADAPTER" ]; then
    .venv/bin/python analysis/probing.py \
        --model_id $MODEL \
        --label $LABEL \
        --n_examples 50
else
    .venv/bin/python analysis/probing.py \
        --model_id $MODEL \
        --adapter_path $ADAPTER \
        --label $LABEL \
        --n_examples 50
fi

echo "Done (${LABEL})."
