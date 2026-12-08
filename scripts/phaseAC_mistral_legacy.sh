#!/bin/bash
#SBATCH --job-name=niah-phaseAC
#SBATCH --output=logs/phaseAC_%A_%a.out
#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --array=0-9
#SBATCH --exclude=cs-1-2

# Phase AC: Mistral training-seed replicates in the original training stack. Retraining Mistral-7B-v0.1
# with transformers 5.2 / PEFT 0.18.1 / TRL 0.28 gives degenerate en-SFT and ar-SFT adapters even with
# seed 42 (phaseAB). .venv-legacy has transformers 4.57.3, PEFT 0.18.0, TRL 0.25.1, bitsandbytes 0.48.2
# (the stack before the 2026-08-08 upgrade). Training runs there; evaluation runs in .venv, which is
# how the original Mistral adapters were evaluated.
#   0-1  validation: en-SFT and ar-SFT with seed 42 (should match the original adapters)
#   2-9  en-SFT, matched English, ar-SFT, zh-SFT x seeds 1, 2
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TORCHDYNAMO_DISABLE=1
M=mistralai/Mistral-7B-v0.1
ADAPTERS=(en_sft en_matched ar_sft zh_sft)
declare -A DATA=([en_sft]=en [en_matched]=xquad_en [ar_sft]=ar [zh_sft]=zh)
i=$SLURM_ARRAY_TASK_ID
if (( i < 2 )); then
    AD=$([[ $i == 0 ]] && echo en_sft || echo ar_sft); SEED=42
else
    AD=${ADAPTERS[$(((i - 2) / 2))]}; SEED=$(((i - 2) % 2 + 1))
fi
A=models/seeds_legacy/mistral_${AD}_s${SEED}
NAME=mistral_${AD}_s${SEED}
echo "=== phaseAC: $NAME (data ${DATA[$AD]}, seed $SEED, legacy training stack) ==="
if [[ ! -f "$A/adapter_model.safetensors" ]]; then
    .venv-legacy/bin/python -u scripts/train.py --model_id $M --data_langs ${DATA[$AD]} --seed $SEED --out $A
fi
.venv/bin/python -u scripts/evaluate.py \
    --model_id $M --adapter_path $A \
    --langs ar zh hi th de es \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --seed_per_cell \
    --save_preds \
    --out metrics/preds_phaseAC_${NAME}.json
echo "phaseAC $NAME done."
