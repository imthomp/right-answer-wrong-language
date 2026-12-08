#!/bin/bash
#SBATCH --job-name=niah-phaseE
#SBATCH --output=logs/phaseE_%j.out
#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=matrix

# Phase E: translation pipeline experiments (extract_then_translate, translate_then_extract)
# Runs Llama-3.1-8B (base + tuned) on ar and zh, factual needle, coarse grid.
# Compares against standard pipeline results from phaseB.

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1

MODEL=meta-llama/Llama-3.1-8B
ADAPTER=models/llama3.1_finetuned
LANGS="ar zh"
GRID=coarse
N=50

for PIPELINE in extract_then_translate translate_then_extract; do
    echo "=== Pipeline: $PIPELINE ==="

    .venv/bin/python scripts/evaluate.py \
        --model_id $MODEL \
        --langs $LANGS \
        --needle_types factual \
        --grid $GRID \
        --n_examples $N \
        --pipeline $PIPELINE \
        --out metrics/Llama-3.1-8B_base_phaseE_${PIPELINE}.json

    .venv/bin/python scripts/evaluate.py \
        --model_id $MODEL \
        --adapter_path $ADAPTER \
        --langs $LANGS \
        --needle_types factual \
        --grid $GRID \
        --n_examples $N \
        --pipeline $PIPELINE \
        --out metrics/Llama-3.1-8B_tuned_phaseE_${PIPELINE}.json
done

echo "Phase E done."
