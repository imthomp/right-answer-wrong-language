#!/bin/bash
#SBATCH --job-name=niah-phaseK-morescript
#SBATCH --output=logs/phaseK_morescript_%j.out
#SBATCH --time=10:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2

# Phase K: extend script-general transfer to Bengali (Bangla script) and Korean (Hangul).
# These are typologically distinct from Arabic and Chinese. If ar-SFT/zh-SFT transfer
# to bn and ko, the skill spans at least 6 distinct writing systems.
#
# PREREQUISITE: run scripts/download_tydi.py on the LOGIN NODE first to populate
# data/xquad/bn/ and data/xquad/ko/ from TyDiQA GoldP.

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1
export TORCHDYNAMO_DISABLE=1
export CUDA_LAUNCH_BLOCKING=1

MODEL=meta-llama/Llama-3.1-8B

# --- Check data is present ---
for LANG in bn ko; do
    if [ ! -d "data/xquad/${LANG}" ]; then
        echo "ERROR: data/xquad/${LANG} not found."
        echo "Run: python scripts/download_tydi.py   (on login node, needs internet)"
        exit 1
    fi
done

# --- Evaluate existing adapters on bn and ko (zero-shot transfer) ---
echo "=== Zero-shot transfer: existing adapters on bn and ko ==="
for ADAPTER_PATH in \
    models/llama3.1_finetuned \
    models/llama3.1_finetuned_xling_ar \
    models/llama3.1_finetuned_xling_zh; do

    TAG=$(basename $ADAPTER_PATH)
    .venv/bin/python scripts/evaluate.py \
        --model_id $MODEL \
        --adapter_path $ADAPTER_PATH \
        --langs bn ko \
        --needle_types factual \
        --grid coarse \
        --n_examples 50 \
        --out metrics/Llama-3.1-8B_${TAG}_eval_bn_ko_phaseK.json
done

# --- Train bn-SFT and ko-SFT on Llama ---
for LANG in bn ko; do
    echo "=== Training ${LANG}-SFT ==="
    .venv/bin/python scripts/train.py \
        --model_id $MODEL \
        --data_langs $LANG \
        --epochs 3 \
        --out models/llama3.1_finetuned_xling_${LANG}

    echo "=== Evaluating ${LANG}-SFT on ar zh hi th bn ko ==="
    .venv/bin/python scripts/evaluate.py \
        --model_id $MODEL \
        --adapter_path models/llama3.1_finetuned_xling_${LANG} \
        --langs ar zh hi th bn ko \
        --needle_types factual \
        --grid coarse \
        --n_examples 50 \
        --out metrics/Llama-3.1-8B_xling_sft_${LANG}_eval_all_phaseK.json
done

echo "Phase K more-scripts done."
