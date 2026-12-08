#!/bin/bash
#SBATCH --job-name=niah-phaseT-matched
#SBATCH --output=logs/phaseT_matched_%A_%a.out
#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs,cs2
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2
#SBATCH --array=0-1

# Phase T: matched en-SFT (trained on the 1,190 XQuAD-en items the needles come from) for
# Gemma-7B and Mistral-7B, then seeded evaluation with saved preds. Controls for content
# familiarity in their residual ar/zh-SFT transfer gain. cs3 excluded (B200 unsupported).

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TORCHDYNAMO_DISABLE=1

MODELS=(google/gemma-7b mistralai/Mistral-7B-v0.1)
NAMES=(gemma mistral)
ADIRS=(models/gemma-7b_finetuned_xquad_en_matched models/Mistral-7B-v0.1_finetuned_xquad_en_matched)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
NAME=${NAMES[$SLURM_ARRAY_TASK_ID]}
ADIR=${ADIRS[$SLURM_ARRAY_TASK_ID]}

echo "=== phaseT: train matched en-SFT for $MODEL ==="
.venv/bin/python -u scripts/train.py --model_id $MODEL --data_langs xquad_en --epochs 3 --out $ADIR

echo "=== phaseT: evaluate $NAME matched en-SFT ==="
.venv/bin/python -u scripts/evaluate.py \
    --model_id $MODEL --adapter_path $ADIR \
    --langs ar zh hi th de es --needle_types factual --grid coarse --n_examples 50 \
    --seed_per_cell --save_preds \
    --out metrics/preds_phaseS_${NAME}_en_matched.json
echo "phaseT $NAME done."
