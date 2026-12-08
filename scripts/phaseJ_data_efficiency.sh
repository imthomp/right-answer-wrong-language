#!/bin/bash
#SBATCH --job-name=niah-phaseJ-dataeff
#SBATCH --output=logs/phaseJ_dataeff_%j.out
#SBATCH --time=10:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2

# Phase J: data efficiency curve for ar-SFT on Llama-3.1-8B.
# Trains at 4 example counts (100, 300, 600, 1190) and evaluates each on
# ar, zh, hi, th (factual, coarse grid). Shows how quickly the script-general
# skill emerges — and at what point practitioners get diminishing returns.
# 1190 results reuse the Phase F/H adapter; 100/300/600 are new.

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1
export TORCHDYNAMO_DISABLE=1
export CUDA_LAUNCH_BLOCKING=1

MODEL=meta-llama/Llama-3.1-8B
LANGS="ar zh hi th"

for N in 100 300 600; do
    echo "=== Training ar-SFT (n=${N}) ==="
    .venv/bin/python scripts/train.py \
        --model_id $MODEL \
        --data_langs ar \
        --epochs 3 \
        --max_examples $N \
        --out models/llama3.1_finetuned_xling_ar_n${N}

    echo "=== Evaluating ar-SFT (n=${N}) on ar zh hi th ==="
    .venv/bin/python scripts/evaluate.py \
        --model_id $MODEL \
        --adapter_path models/llama3.1_finetuned_xling_ar_n${N} \
        --langs $LANGS \
        --needle_types factual \
        --grid coarse \
        --n_examples 50 \
        --out metrics/Llama-3.1-8B_xling_sft_ar_n${N}_eval_phaseJ.json
done

# n=1190 uses the existing adapter from Phase F (no retraining needed).
echo "=== Evaluating ar-SFT (n=1190, Phase F adapter) already in metrics ==="
# Results: metrics/Llama-3.1-8B_xling_sft_ar_eval_all_phaseI.json (ar row)
# or metrics/Llama-3.1-8B_xling_sft_ar_eval_hi_phaseH.json + phaseG cross-eval
# No additional run needed.

echo "Phase J data efficiency done."
