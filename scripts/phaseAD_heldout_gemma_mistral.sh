#!/bin/bash
#SBATCH --job-name=niah-phaseAD
#SBATCH --output=logs/phaseAD_%A_%a.out
#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --array=0-5

# Phase AD (persona review round 3): held-out-content adapters for Gemma and Mistral, as phaseZ did for
# Llama. ar-SFT, zh-SFT and the matched English adapter are trained on XQuAD without the needle paragraphs
# (scripts/train.py --exclude_needle_pool), all three of a family in ONE library environment: Gemma in .venv
# (its seed replicates are healthy there), Mistral in .venv-legacy (the current stack gives degenerate
# Mistral adapters). Evaluation in .venv, standard seeded grid, as phaseS/phaseZ.
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TORCHDYNAMO_DISABLE=1
FAMS=(gemma mistral)
declare -A MODEL=([gemma]=google/gemma-7b [mistral]=mistralai/Mistral-7B-v0.1)
declare -A TRAINPY=([gemma]=.venv/bin/python [mistral]=.venv-legacy/bin/python)
ADS=(ar_sft zh_sft en_matched)
declare -A DATA=([ar_sft]=ar [zh_sft]=zh [en_matched]=xquad_en)
FAM=${FAMS[$((SLURM_ARRAY_TASK_ID / 3))]}
AD=${ADS[$((SLURM_ARRAY_TASK_ID % 3))]}
M=${MODEL[$FAM]}
A=models/heldout/${FAM}_${AD}_heldout
NAME=${FAM}_${AD}_heldout
echo "=== phaseAD: $NAME ($M, data ${DATA[$AD]}, trained with ${TRAINPY[$FAM]}) ==="
if [[ ! -f "$A/adapter_model.safetensors" ]]; then
    ${TRAINPY[$FAM]} -u scripts/train.py --model_id $M --data_langs ${DATA[$AD]} --exclude_needle_pool --out $A
fi
.venv/bin/python -u scripts/evaluate.py \
    --model_id $M --adapter_path $A \
    --langs ar zh hi th de es \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --seed_per_cell \
    --save_preds \
    --out metrics/preds_phaseAD_${NAME}.json
echo "phaseAD $NAME done."
