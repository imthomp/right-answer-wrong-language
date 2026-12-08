#!/bin/bash
#SBATCH --job-name=niah-phaseO-matched-en
#SBATCH --output=logs/phaseO_matched_en_%j.out
#SBATCH --time=5:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs2
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2

# Phase O (matched en-SFT): critical reviewer-requested control experiment.
# Train en-SFT on the same 1,190 XQuAD English passages used to train non-Latin adapters,
# then evaluate on the same 4 non-Latin languages (ar, zh, hi, th).
# This controls for the training-data volume asymmetry (87k SQuAD train vs 1,190 XQuAD)
# and the train/test passage overlap that reviewers flag as a confound.
# Expected: if the current transfer matrix is driven by content familiarity rather than
# script-general skill, matched en-SFT should approach non-Latin adapter performance.
# If not, the script-transferable skill account survives.

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1
export TORCHDYNAMO_DISABLE=1
export CUDA_LAUNCH_BLOCKING=1

MODEL=meta-llama/Llama-3.1-8B

echo "=== Training matched en-SFT on 1,190 XQuAD English passages ==="
.venv/bin/python scripts/train.py \
    --model_id $MODEL \
    --data_langs xquad_en \
    --epochs 3 \
    --out models/llama3.1_finetuned_xquad_en_matched

echo "=== Evaluating matched en-SFT in-language (English) ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xquad_en_matched \
    --langs en \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/Llama-3.1-8B_xquad_en_matched_eval_en_phaseO.json

echo "=== Evaluating matched en-SFT cross-lingual (ar zh hi th) ==="
.venv/bin/python scripts/evaluate.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xquad_en_matched \
    --langs ar zh hi th \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --out metrics/Llama-3.1-8B_xquad_en_matched_eval_xling_phaseO.json

echo "Phase O matched en-SFT done."
