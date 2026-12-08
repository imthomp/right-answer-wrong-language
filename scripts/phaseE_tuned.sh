#!/bin/bash
#SBATCH --job-name=niah-phaseE-tuned
#SBATCH --output=logs/phaseE_tuned_%j.out
#SBATCH --time=6:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1

MODEL=meta-llama/Llama-3.1-8B
ADAPTER=models/llama3.1_finetuned

for PIPELINE in extract_then_translate translate_then_extract; do
    echo "=== Tuned | Pipeline: $PIPELINE ==="
    .venv/bin/python scripts/evaluate.py \
        --model_id $MODEL \
        --adapter_path $ADAPTER \
        --langs ar zh \
        --needle_types factual \
        --grid coarse \
        --n_examples 50 \
        --pipeline $PIPELINE \
        --out metrics/Llama-3.1-8B_tuned_phaseE_${PIPELINE}.json
done

echo "Phase E tuned done."
