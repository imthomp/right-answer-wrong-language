#!/bin/bash
#SBATCH --job-name=niah-aya-langswitch
#SBATCH --output=logs/phaseD_aya_langswitch_%j.out
#SBATCH --time=2:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2

# Confirm aya language-switching hypothesis (Limitations §):
# aya-expanse-8b drops on temporal+named_entity zh/ar because it generates answers
# in the haystack language. --save_preds lets us inspect raw outputs.

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1

.venv/bin/python scripts/evaluate.py \
    --model_id CohereForAI/aya-expanse-8b \
    --langs zh ar \
    --needle_types temporal named_entity \
    --grid coarse \
    --n_examples 10 \
    --chat \
    --save_preds \
    --out metrics/aya_langswitch_preds.json

echo "Done."
