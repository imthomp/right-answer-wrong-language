#!/bin/bash
#SBATCH --job-name=niah-phaseS-repl
#SBATCH --output=logs/phaseS_repl_%A_%a.out
#SBATCH --time=2:30:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs,cs2
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2
#SBATCH --array=0-21

# Phase S: seeded, prediction-saving runs for the reframed paper.
#   0-5   Llama-3.1-8B adapters (seeded transfer matrix; base/en-SFT already in phaseQ/R)
#   6-13  Gemma-7B   base/en/ar/zh standard; base+en demo; base+en needle-absent
#   14-21 Mistral-7B same
# cs3 excluded: B200 GPUs unsupported by the installed PyTorch.

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TORCHDYNAMO_DISABLE=1

L=meta-llama/Llama-3.1-8B
G=google/gemma-7b
M=mistralai/Mistral-7B-v0.1
DEMO=(--demo_idx 1102)
ABSENT=(--needle_absent)

case $SLURM_ARRAY_TASK_ID in
  0)  NAME=llama_ar_sft;      ARGS=(--model_id $L --adapter_path models/llama3.1_finetuned_xling_ar) ;;
  1)  NAME=llama_zh_sft;      ARGS=(--model_id $L --adapter_path models/llama3.1_finetuned_xling_zh) ;;
  2)  NAME=llama_hi_sft;      ARGS=(--model_id $L --adapter_path models/llama3.1_finetuned_xling_hi) ;;
  3)  NAME=llama_th_sft;      ARGS=(--model_id $L --adapter_path models/llama3.1_finetuned_xling_th) ;;
  4)  NAME=llama_de_sft;      ARGS=(--model_id $L --adapter_path models/llama3.1_finetuned_xling_de) ;;
  5)  NAME=llama_en_matched;  ARGS=(--model_id $L --adapter_path models/llama3.1_finetuned_xquad_en_matched) ;;
  6)  NAME=gemma_base;        ARGS=(--model_id $G) ;;
  7)  NAME=gemma_en_sft;      ARGS=(--model_id $G --adapter_path models/gemma-7b_finetuned) ;;
  8)  NAME=gemma_ar_sft;      ARGS=(--model_id $G --adapter_path models/gemma-7b_finetuned_xling_ar) ;;
  9)  NAME=gemma_zh_sft;      ARGS=(--model_id $G --adapter_path models/gemma-7b_finetuned_xling_zh) ;;
  10) NAME=gemma_base_demo;   ARGS=(--model_id $G "${DEMO[@]}") ;;
  11) NAME=gemma_en_sft_demo; ARGS=(--model_id $G --adapter_path models/gemma-7b_finetuned "${DEMO[@]}") ;;
  12) NAME=gemma_base_needle_absent;   ARGS=(--model_id $G "${ABSENT[@]}") ;;
  13) NAME=gemma_en_sft_needle_absent; ARGS=(--model_id $G --adapter_path models/gemma-7b_finetuned "${ABSENT[@]}") ;;
  14) NAME=mistral_base;        ARGS=(--model_id $M) ;;
  15) NAME=mistral_en_sft;      ARGS=(--model_id $M --adapter_path models/Mistral-7B-v0.1_finetuned) ;;
  16) NAME=mistral_ar_sft;      ARGS=(--model_id $M --adapter_path models/Mistral-7B-v0.1_finetuned_xling_ar) ;;
  17) NAME=mistral_zh_sft;      ARGS=(--model_id $M --adapter_path models/Mistral-7B-v0.1_finetuned_xling_zh) ;;
  18) NAME=mistral_base_demo;   ARGS=(--model_id $M "${DEMO[@]}") ;;
  19) NAME=mistral_en_sft_demo; ARGS=(--model_id $M --adapter_path models/Mistral-7B-v0.1_finetuned "${DEMO[@]}") ;;
  20) NAME=mistral_base_needle_absent;   ARGS=(--model_id $M "${ABSENT[@]}") ;;
  21) NAME=mistral_en_sft_needle_absent; ARGS=(--model_id $M --adapter_path models/Mistral-7B-v0.1_finetuned "${ABSENT[@]}") ;;
esac

echo "=== phaseS: $NAME ==="
.venv/bin/python -u scripts/evaluate.py \
    "${ARGS[@]}" \
    --langs ar zh hi th de es \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --seed_per_cell \
    --save_preds \
    --out metrics/preds_phaseS_${NAME}.json
echo "phaseS $NAME done."
