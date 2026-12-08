#!/bin/bash
#SBATCH --partition=cs2
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2
#SBATCH --time=4:00:00
#SBATCH --job-name=latin_transfer_niah
#SBATCH --array=0-3
#SBATCH --output=logs/phaseN_latin_transfer_%A_%a.out

# Discriminating test: do non-Latin adapters (ar/zh/th) transfer to Latin-script targets
# (de, es)? Under "script-agnostic copying", transfer should be as strong as to non-Latin
# targets. Under "script-specific localization", transfer should be absent or much weaker.
# Also runs en-SFT baseline on de/es for the comparison anchor.

export HF_HUB_OFFLINE=1
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script

ADAPTERS=(
    "models/llama3.1_finetuned"
    "models/llama3.1_finetuned_xling_ar"
    "models/llama3.1_finetuned_xling_zh"
    "models/llama3.1_finetuned_xling_th"
)
TAGS=(
    "en_sft"
    "ar_sft"
    "zh_sft"
    "th_sft"
)

ADAPTER=${ADAPTERS[$SLURM_ARRAY_TASK_ID]}
TAG=${TAGS[$SLURM_ARRAY_TASK_ID]}
OUT="metrics/Llama-3.1-8B_${TAG}_eval_de_es_phaseN.json"

echo "Running: adapter=${ADAPTER} langs=de es -> ${OUT}"

.venv/bin/python scripts/evaluate.py \
    --model_id meta-llama/Llama-3.1-8B \
    --adapter_path "${ADAPTER}" \
    --langs de es \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out "${OUT}"

echo "Done: ${OUT}"
