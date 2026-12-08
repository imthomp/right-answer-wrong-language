#!/bin/bash
#SBATCH --job-name=niah-phaseJ-generalize
#SBATCH --output=logs/phaseJ_generalize_%j.out
#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2

# Phase J: task generalization test.
# Evaluates base, en-SFT, ar-SFT, zh-SFT on standard extractive XQuAD QA
# (no NIAH haystack stuffing). If adapters trained on NIAH-style data improve
# direct extractive QA, the script-general span extraction skill is task-general,
# not specific to the long-context retrieval setting.

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1

MODEL=meta-llama/Llama-3.1-8B
LANGS="ar zh hi th"
N=200   # examples per language — enough for stable F1 estimates

echo "=== Base model ==="
.venv/bin/python scripts/evaluate_qa_direct.py \
    --model_id $MODEL \
    --langs $LANGS \
    --n_examples $N \
    --out metrics/qa_direct_llama_base_phaseJ.json

echo "=== English SFT ==="
.venv/bin/python scripts/evaluate_qa_direct.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned \
    --langs $LANGS \
    --n_examples $N \
    --out metrics/qa_direct_llama_en_sft_phaseJ.json

echo "=== ar-SFT ==="
.venv/bin/python scripts/evaluate_qa_direct.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xling_ar \
    --langs $LANGS \
    --n_examples $N \
    --out metrics/qa_direct_llama_ar_sft_phaseJ.json

echo "=== zh-SFT ==="
.venv/bin/python scripts/evaluate_qa_direct.py \
    --model_id $MODEL \
    --adapter_path models/llama3.1_finetuned_xling_zh \
    --langs $LANGS \
    --n_examples $N \
    --out metrics/qa_direct_llama_zh_sft_phaseJ.json

echo "Phase J generalization done."
