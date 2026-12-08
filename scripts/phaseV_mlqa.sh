#!/bin/bash
#SBATCH --job-name=niah-phaseV-mlqa
#SBATCH --output=logs/phaseV_%A_%a.out
#SBATCH --time=2:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --array=0-7

# Phase V: MLQA G-XLT (English question, non-English context, span F1 vs context-language gold),
# 1000 items per language, predictions saved with parallel English gold.
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TORCHDYNAMO_DISABLE=1
case $SLURM_ARRAY_TASK_ID in
  0) N=llama_base;   A=(--model_id meta-llama/Llama-3.1-8B) ;;
  1) N=llama_en_sft; A=(--model_id meta-llama/Llama-3.1-8B --adapter_path models/llama3.1_finetuned) ;;
  2) N=llama_inst;   A=(--model_id meta-llama/Llama-3.1-8B-Instruct --chat) ;;
  3) N=qwen25_inst;  A=(--model_id Qwen/Qwen2.5-7B-Instruct --chat) ;;
  4) N=qwen3;        A=(--model_id Qwen/Qwen3-8B --chat) ;;
  5) N=gemma2_inst;  A=(--model_id google/gemma-2-9b-it --chat) ;;
  6) N=mistral_inst; A=(--model_id mistralai/Mistral-7B-Instruct-v0.3 --chat) ;;
  7) N=aya;          A=(--model_id CohereForAI/aya-expanse-8b --chat) ;;
esac
.venv/bin/python -u scripts/evaluate_mlqa.py "${A[@]}" --out metrics/mlqa_${N}.json
