#!/bin/bash
#SBATCH --job-name=niah-phaseT-translate
#SBATCH --output=logs/phaseT_translate_%j.out
#SBATCH --time=3:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs,cs2
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2

# Phase T: NLLB-translate all non-English predictions to English (MLNeedle-style scoring check).
# Rerun after phaseT_matched finishes to pick up the new prediction files (cached; only new strings run).
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
.venv/bin/python -u analysis/translate_preds.py
