#!/bin/bash
#SBATCH --job-name=niah-phaseX
#SBATCH --output=logs/phaseX_%A_%a.out
#SBATCH --time=6:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --array=0-8

# Phase X: (a) question in the haystack language (mechanism test: does question language drive answer
# language?), (b) larger models: Qwen2.5-32B-Instruct (standard + needle-absent), Llama-3-70B base.
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TORCHDYNAMO_DISABLE=1
L=meta-llama/Llama-3.1-8B
case $SLURM_ARRAY_TASK_ID in
  0) N=llama_base_qsame;    A=(--model_id $L --question_lang same) ;;
  1) N=llama_en_sft_qsame;  A=(--model_id $L --adapter_path models/llama3.1_finetuned --question_lang same) ;;
  2) N=llama_inst_qsame;    A=(--model_id meta-llama/Llama-3.1-8B-Instruct --chat --question_lang same) ;;
  3) N=qwen25_inst_qsame;   A=(--model_id Qwen/Qwen2.5-7B-Instruct --chat --question_lang same) ;;
  4) N=gemma2_inst_qsame;   A=(--model_id google/gemma-2-9b-it --chat --question_lang same) ;;
  5) N=mistral_inst_qsame;  A=(--model_id mistralai/Mistral-7B-Instruct-v0.3 --chat --question_lang same) ;;
  6) N=qwen32_inst_standard;      A=(--model_id Qwen/Qwen2.5-32B-Instruct --chat) ;;
  7) N=qwen32_inst_needle_absent; A=(--model_id Qwen/Qwen2.5-32B-Instruct --chat --needle_absent) ;;
  8) N=llama70_base_standard;     A=(--model_id meta-llama/Meta-Llama-3-70B) ;;
esac
echo "=== phaseX: $N ==="
.venv/bin/python -u scripts/evaluate.py "${A[@]}" --langs ar zh hi th de es --needle_types factual \
    --grid coarse --n_examples 50 --seed_per_cell --save_preds --out metrics/preds_phaseX_${N}.json
