#!/bin/bash
#SBATCH --job-name=niah-phaseAF
#SBATCH --output=logs/phaseAF_%A_%a.out
#SBATCH --time=3:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --array=0-5

# Phase AF (persona review, round 4): NIAH with contamination-free needles (invented facts, non-numeric
# answers; data/synthetic_needles.json). Systems as in the main NIAH results: Llama-3.1-8B base and en-SFT,
# Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct (chat), plus needle-absent floors for base and en-SFT.
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TORCHDYNAMO_DISABLE=1
L=meta-llama/Llama-3.1-8B
case $SLURM_ARRAY_TASK_ID in
  0) NAME=llama_base;        ARGS=(--model_id $L) ;;
  1) NAME=llama_en_sft;      ARGS=(--model_id $L --adapter_path models/llama3.1_finetuned) ;;
  2) NAME=llama_inst;        ARGS=(--model_id meta-llama/Llama-3.1-8B-Instruct --chat) ;;
  3) NAME=qwen25_inst;       ARGS=(--model_id Qwen/Qwen2.5-7B-Instruct --chat) ;;
  4) NAME=llama_base_absent; ARGS=(--model_id $L --needle_absent) ;;
  5) NAME=llama_en_sft_absent; ARGS=(--model_id $L --adapter_path models/llama3.1_finetuned --needle_absent) ;;
esac
echo "=== phaseAF: $NAME ==="
.venv/bin/python -u scripts/evaluate_synthetic.py "${ARGS[@]}" --out metrics/preds_synth_${NAME}.json
echo "phaseAF $NAME done."
