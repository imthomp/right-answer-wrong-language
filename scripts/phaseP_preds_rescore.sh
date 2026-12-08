#!/bin/bash
#SBATCH --job-name=niah-phaseP-preds
#SBATCH --output=logs/phaseP_preds_%A_%a.out
#SBATCH --time=2:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs,cs2
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2
#SBATCH --array=0-7

# Phase P: re-run the transfer matrix with per-example predictions saved, so it can be
# rescored against native-script gold OR the parallel XQuAD-en gold (output-language audit).

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TORCHDYNAMO_DISABLE=1

NAMES=(base en_sft ar_sft zh_sft hi_sft th_sft en_matched de_sft)
ADAPTERS=("" models/llama3.1_finetuned models/llama3.1_finetuned_xling_ar
          models/llama3.1_finetuned_xling_zh models/llama3.1_finetuned_xling_hi
          models/llama3.1_finetuned_xling_th models/llama3.1_finetuned_xquad_en_matched
          models/llama3.1_finetuned_xling_de)

NAME=${NAMES[$SLURM_ARRAY_TASK_ID]}
ADAPTER=${ADAPTERS[$SLURM_ARRAY_TASK_ID]}
ADAPTER_ARG=()
[[ -n "$ADAPTER" ]] && ADAPTER_ARG=(--adapter_path "$ADAPTER")

echo "=== phaseP: $NAME (${ADAPTER:-no adapter}) ==="
.venv/bin/python scripts/evaluate.py \
    --model_id meta-llama/Llama-3.1-8B \
    "${ADAPTER_ARG[@]}" \
    --langs ar zh hi th de es \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --save_preds \
    --out metrics/preds_phaseP_${NAME}.json
echo "phaseP $NAME done."
