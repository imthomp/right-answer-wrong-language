#!/bin/bash
#SBATCH --job-name=niah-phaseAE
#SBATCH --output=logs/phaseAE_%A_%a.out
#SBATCH --time=2:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --array=0-8

# Phase AE (persona review round 3): needle-absent floors of the transfer adapters. The matched English
# adapter was trained on the English XQuAD questions and answers that SA F1 credits, so a higher
# needle-absent SA floor than ar/zh-SFT would measure how much that helps it. Same seeded needle-absent
# protocol as phaseQ/phaseS (--needle_absent). Original (seed-42) adapters.
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TORCHDYNAMO_DISABLE=1
FAMS=(llama gemma mistral)
declare -A MODEL=([llama]=meta-llama/Llama-3.1-8B [gemma]=google/gemma-7b [mistral]=mistralai/Mistral-7B-v0.1)
declare -A PREFIX=([llama]=llama3.1_finetuned [gemma]=gemma-7b_finetuned [mistral]=Mistral-7B-v0.1_finetuned)
ADS=(en_matched ar_sft zh_sft)
declare -A SUFFIX=([en_matched]=_xquad_en_matched [ar_sft]=_xling_ar [zh_sft]=_xling_zh)
FAM=${FAMS[$((SLURM_ARRAY_TASK_ID / 3))]}
AD=${ADS[$((SLURM_ARRAY_TASK_ID % 3))]}
A=models/${PREFIX[$FAM]}${SUFFIX[$AD]}
NAME=${FAM}_${AD}_needle_absent
echo "=== phaseAE: $NAME ($A) ==="
.venv/bin/python -u scripts/evaluate.py \
    --model_id ${MODEL[$FAM]} --adapter_path $A --needle_absent \
    --langs ar zh hi th de es \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --seed_per_cell \
    --save_preds \
    --out metrics/preds_phaseAE_${NAME}.json
echo "phaseAE $NAME done."
