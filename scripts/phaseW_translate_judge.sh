#!/bin/bash
#SBATCH --job-name=niah-phaseW-judge
#SBATCH --output=logs/phaseW_%j.out
#SBATCH --time=3:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=96G

# Phase W: translate new predictions (phaseU, MLQA) with NLLB, then LLM-judge a stratified sample.
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TORCHDYNAMO_DISABLE=1
.venv/bin/python -u analysis/translate_preds.py
.venv/bin/python -u analysis/judge_answers.py
