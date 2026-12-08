#!/bin/bash
#SBATCH --job-name=niah-phaseZ
#SBATCH --output=logs/phaseZ_%A_%a.out
#SBATCH --time=5:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs,cs2
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2
#SBATCH --array=0-5

# Phase Z (persona review, long paper):
#   0-3  held-out-content adapters: XQuAD training data without the 35 needle paragraphs (990 items),
#        plus a size-matched SQuAD English adapter; then the standard seeded evaluation (as phaseS)
#   4-5  topic-cue control: needle replaced by another same-article paragraph without the answer
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TORCHDYNAMO_DISABLE=1
L=meta-llama/Llama-3.1-8B

train() {   # $1 = adapter dir, rest = scripts/train.py args
    local out=$1; shift
    if [[ ! -f "$out/adapter_model.safetensors" ]]; then
        .venv/bin/python -u scripts/train.py --model_id $L --out "$out" "$@"
    fi
}

case $SLURM_ARRAY_TASK_ID in
  0) A=models/llama3.1_xling_ar_heldout;   train $A --data_langs ar --exclude_needle_pool;      NAME=llama_ar_sft_heldout;   ARGS=(--adapter_path $A) ;;
  1) A=models/llama3.1_xling_zh_heldout;   train $A --data_langs zh --exclude_needle_pool;      NAME=llama_zh_sft_heldout;   ARGS=(--adapter_path $A) ;;
  2) A=models/llama3.1_xquad_en_heldout;   train $A --data_langs xquad_en --exclude_needle_pool; NAME=llama_en_matched_heldout; ARGS=(--adapter_path $A) ;;
  3) A=models/llama3.1_squad_en_n990;      train $A --data_langs en --max_examples 990;          NAME=llama_en_sft_n990;      ARGS=(--adapter_path $A) ;;
  4) NAME=llama_base_cue;   ARGS=(--cue_needle) ;;
  5) NAME=llama_en_sft_cue; ARGS=(--adapter_path models/llama3.1_finetuned --cue_needle) ;;
esac

echo "=== phaseZ: $NAME ==="
.venv/bin/python -u scripts/evaluate.py --model_id $L \
    "${ARGS[@]}" \
    --langs ar zh hi th de es \
    --needle_types factual \
    --grid coarse \
    --n_examples 50 \
    --seed_per_cell \
    --save_preds \
    --out metrics/preds_phaseZ_${NAME}.json
echo "phaseZ $NAME done."
