#!/bin/bash
#SBATCH --job-name=niah-phaseAA
#SBATCH --output=logs/phaseAA_%A_%a.out
#SBATCH --time=8:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs,cs2
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2
#SBATCH --array=0-23

# Phase AA: training-seed replicates of the transfer adapters (the main results train each adapter once,
# seed 42). Task = family (Llama / Gemma / Mistral) x adapter (en-SFT on SQuAD, matched English on XQuAD,
# ar-SFT, zh-SFT) x seed (1, 2); each trains with scripts/train.py --seed, then runs the standard seeded
# evaluation exactly as phaseS (same haystacks).
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TORCHDYNAMO_DISABLE=1

FAMILIES=(llama gemma mistral)
declare -A MODEL=([llama]=meta-llama/Llama-3.1-8B [gemma]=google/gemma-7b [mistral]=mistralai/Mistral-7B-v0.1)
ADAPTERS=(en_sft en_matched ar_sft zh_sft)
declare -A DATA=([en_sft]=en [en_matched]=xquad_en [ar_sft]=ar [zh_sft]=zh)
SEEDS=(1 2)

i=$SLURM_ARRAY_TASK_ID
FAM=${FAMILIES[$((i / 8))]}
AD=${ADAPTERS[$(((i / 2) % 4))]}
SEED=${SEEDS[$((i % 2))]}
M=${MODEL[$FAM]}
A=models/seeds/${FAM}_${AD}_s${SEED}
NAME=${FAM}_${AD}_s${SEED}

echo "=== phaseAA: $NAME ($M, data ${DATA[$AD]}, seed $SEED) ==="
if [[ ! -f "$A/adapter_model.safetensors" ]]; then
    .venv/bin/python -u scripts/train.py --model_id $M --data_langs ${DATA[$AD]} --seed $SEED --out $A
fi
.venv/bin/python -u scripts/evaluate.py \
    --model_id $M --adapter_path $A \
    --langs ar zh hi th de es \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --seed_per_cell \
    --save_preds \
    --out metrics/preds_phaseAA_${NAME}.json
echo "phaseAA $NAME done."
