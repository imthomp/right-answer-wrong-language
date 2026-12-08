#!/bin/bash
#SBATCH --job-name=niah-phaseJ-dataeff
#SBATCH --output=logs/phaseJ_dataeff_%a_%j.out
#SBATCH --array=0-2
#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2

# Data efficiency curve: each array task trains ar-SFT at a different size.
# Array 0=100, 1=300, 2=600. (n=1190 reuses the Phase F adapter.)
# All three run in parallel — total wall time ~3-4h instead of 10h.

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1
export TORCHDYNAMO_DISABLE=1
export CUDA_LAUNCH_BLOCKING=1

SIZES=(100 300 600)
N=${SIZES[$SLURM_ARRAY_TASK_ID]}
MODEL=meta-llama/Llama-3.1-8B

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
    --langs ar zh hi th \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/Llama-3.1-8B_xling_sft_ar_n${N}_eval_phaseJ.json

echo "Done (n=${N})."
