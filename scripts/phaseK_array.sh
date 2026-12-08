#!/bin/bash
#SBATCH --job-name=niah-phaseK
#SBATCH --output=logs/phaseK_%a_%j.out
#SBATCH --array=0-1
#SBATCH --time=6:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2

# Bengali (Bangla) and Korean (Hangul) NIAH — two new scripts beyond XQuAD.
# Each array task handles one language independently. Both run in parallel.
# Array 0=bn (Bengali), 1=ko (Korean).
# PREREQUISITE: scripts/download_tydi.py must have run on login node first.

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1
export TORCHDYNAMO_DISABLE=1
export CUDA_LAUNCH_BLOCKING=1

LANGS=("bn" "ko")
LANG=${LANGS[$SLURM_ARRAY_TASK_ID]}
MODEL=meta-llama/Llama-3.1-8B

if [ ! -d "data/xquad/${LANG}" ]; then
    echo "ERROR: data/xquad/${LANG} not found. Run scripts/download_tydi.py on login node first."
    exit 1
fi

# Zero-shot transfer: existing adapters on this new script
echo "=== Zero-shot: en-SFT on ${LANG} ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned \
    --langs $LANG \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/Llama-3.1-8B_en_sft_eval_${LANG}_phaseK.json

echo "=== Zero-shot: ar-SFT on ${LANG} ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xling_ar \
    --langs $LANG \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/Llama-3.1-8B_ar_sft_eval_${LANG}_phaseK.json

echo "=== Zero-shot: zh-SFT on ${LANG} ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xling_zh \
    --langs $LANG \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/Llama-3.1-8B_zh_sft_eval_${LANG}_phaseK.json

# Train in-language adapter
echo "=== Training ${LANG}-SFT ==="
.venv/bin/python scripts/train.py \
    --model_id $MODEL \
    --data_langs $LANG \
    --epochs 3 \
    --out models/llama3.1_finetuned_xling_${LANG}

echo "=== Evaluating ${LANG}-SFT on ar zh hi th ${LANG} ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xling_${LANG} \
    --langs ar zh hi th $LANG \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/Llama-3.1-8B_xling_sft_${LANG}_eval_all_phaseK.json

echo "Done (${LANG})."
