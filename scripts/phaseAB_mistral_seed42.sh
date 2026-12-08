#!/bin/bash
#SBATCH --job-name=niah-phaseAB
#SBATCH --output=logs/phaseAB_%A_%a.out
#SBATCH --time=3:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs,cs2
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2
#SBATCH --array=0-1

# Phase AB: diagnostic for phaseAA. Mistral's seed-1/2 en-SFT and ar-SFT adapters came out degenerate
# (en-SFT: F1 ~0 at 4k/8k; ar-SFT: Arabic fragments everywhere) while the seed-42 originals, trained under
# earlier library versions, are fine. Retrain those two with seed 42 in the current environment:
# collapse again = software change; healthy = seed instability.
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

FAM=mistral
AD=$([[ $SLURM_ARRAY_TASK_ID == 0 ]] && echo en_sft || echo ar_sft)
SEED=42
M=${MODEL[$FAM]}
A=models/seeds/${FAM}_${AD}_s${SEED}
NAME=${FAM}_${AD}_s${SEED}

echo "=== phaseAB: $NAME ($M, data ${DATA[$AD]}, seed $SEED) ==="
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
    --out metrics/preds_phaseAB_${NAME}.json
echo "phaseAB $NAME done."
