#!/bin/bash
#SBATCH --job-name=niah-phaseJ-gen
#SBATCH --output=logs/phaseJ_gen_%a_%j.out
#SBATCH --array=0-3
#SBATCH --time=1:30:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2

# Task generalization: each array task evaluates one adapter condition on
# standard extractive XQuAD QA (no NIAH). All four run in parallel.
# Array 0=base, 1=en_sft, 2=ar_sft, 3=zh_sft.

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1

MODEL=meta-llama/Llama-3.1-8B
ADAPTERS=("" "models/llama3.1_finetuned" "models/llama3.1_finetuned_xling_ar" "models/llama3.1_finetuned_xling_zh")
LABELS=("base" "en_sft" "ar_sft" "zh_sft")

ADAPTER=${ADAPTERS[$SLURM_ARRAY_TASK_ID]}
LABEL=${LABELS[$SLURM_ARRAY_TASK_ID]}

echo "=== Task generalization: ${LABEL} ==="

if [ -z "$ADAPTER" ]; then
    .venv/bin/python scripts/evaluate_qa_direct.py \
        --model_id $MODEL \
        --langs ar zh hi th \
        --n_examples 200 \
        --out metrics/qa_direct_llama_${LABEL}_phaseJ.json
else
    .venv/bin/python scripts/evaluate_qa_direct.py \
        --model_id $MODEL \
        --adapter_path $ADAPTER \
        --langs ar zh hi th \
        --n_examples 200 \
        --out metrics/qa_direct_llama_${LABEL}_phaseJ.json
fi

echo "Done (${LABEL})."
