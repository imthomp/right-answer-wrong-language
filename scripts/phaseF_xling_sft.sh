#!/bin/bash
#SBATCH --job-name=niah-phaseF-train
#SBATCH --output=logs/phaseF_train_%j.out
#SBATCH --time=6:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2

# Phase F: cross-lingual SFT — train Llama-3.1-8B on XQuAD ar and zh separately,
# then evaluate on the language trained on (factual, coarse grid).
# Adapter comparison: English-SFT (phaseB) vs XQuAD-ar-SFT vs XQuAD-zh-SFT.

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1
export TORCHDYNAMO_DISABLE=1
export CUDA_LAUNCH_BLOCKING=1

MODEL=meta-llama/Llama-3.1-8B

for LANG in ar zh; do
    echo "=== Training on XQuAD $LANG ==="
    .venv/bin/python scripts/train.py \
        --model_id $MODEL \
        --data_langs $LANG \
        --epochs 3 \
        --out models/llama3.1_finetuned_xling_${LANG}

    echo "=== Evaluating on $LANG (xling SFT) ==="
    .venv/bin/python scripts/evaluate.py \
        --model_id $MODEL \
        --adapter_path models/llama3.1_finetuned_xling_${LANG} \
        --langs $LANG \
        --needle_types factual \
        --grid coarse \
        --n_examples 50 \
        --out metrics/Llama-3.1-8B_xling_sft_${LANG}_phaseF.json
done

echo "Phase F done."
