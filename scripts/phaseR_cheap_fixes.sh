#!/bin/bash
#SBATCH --job-name=niah-phaseR-fixes
#SBATCH --output=logs/phaseR_fixes_%A_%a.out
#SBATCH --time=2:30:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs,cs2
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2
#SBATCH --array=0-4

# Phase R: training-free fixes for the English-answer problem (all seeded per cell).
#   0 base + one-shot native-script demo        1 en-SFT + one-shot native-script demo
#   2 Instruct, chat template                   3 Instruct, chat + language instruction
#   4 Instruct, chat, needle absent (memory floor)
# Demo = XQuAD #1102 (outside the 200 needle indices): English question, haystack-language
# context and answer. cs3 excluded: B200 GPUs unsupported by the installed PyTorch.

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TORCHDYNAMO_DISABLE=1

INSTRUCTION="Answer with the exact words copied from the context, in the same language and script as the context."
BASE=meta-llama/Llama-3.1-8B
INST=meta-llama/Llama-3.1-8B-Instruct

case $SLURM_ARRAY_TASK_ID in
  0) NAME=base_demo;          ARGS=(--model_id $BASE --demo_idx 1102) ;;
  1) NAME=en_sft_demo;        ARGS=(--model_id $BASE --adapter_path models/llama3.1_finetuned --demo_idx 1102) ;;
  2) NAME=instruct_chat;      ARGS=(--model_id $INST --chat) ;;
  3) NAME=instruct_chat_lang; ARGS=(--model_id $INST --chat --instruction "$INSTRUCTION") ;;
  4) NAME=instruct_chat_needle_absent; ARGS=(--model_id $INST --chat --needle_absent) ;;
esac

echo "=== phaseR: $NAME ==="
.venv/bin/python -u scripts/evaluate.py \
    "${ARGS[@]}" \
    --langs ar zh hi th de es \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --seed_per_cell \
    --save_preds \
    --out metrics/preds_phaseR_${NAME}.json
echo "phaseR $NAME done."
