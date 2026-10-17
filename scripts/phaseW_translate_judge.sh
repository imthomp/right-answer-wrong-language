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
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TORCHDYNAMO_DISABLE=1
.venv/bin/python -u analysis/translate_preds.py
.venv/bin/python -u analysis/judge_answers.py
