#!/bin/bash
#SBATCH --job-name=niah-phaseAG
#SBATCH --output=logs/phaseAG_%A_%a.out
#SBATCH --time=3:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --array=0-7

# Phase AG (neutral review): Latin-script languages distant from English. German and Spanish confound
# script with closeness to English; Vietnamese and Turkish are Latin-script but unrelated to English.
# Same seeded protocol as phaseQ/phaseU (standard and needle-absent): Llama-3.1-8B base and en-SFT
# (completion prompt), Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct (chat template).
# Partition/QoS given on the sbatch command line.
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TORCHDYNAMO_DISABLE=1
L=meta-llama/Llama-3.1-8B
SYS=(base en_sft llama_inst qwen25_inst)
T=$SLURM_ARRAY_TASK_ID
S=${SYS[$((T / 2))]}
case $S in
  base)        ARGS=(--model_id $L) ;;
  en_sft)      ARGS=(--model_id $L --adapter_path models/llama3.1_finetuned) ;;
  llama_inst)  ARGS=(--model_id meta-llama/Llama-3.1-8B-Instruct --chat) ;;
  qwen25_inst) ARGS=(--model_id Qwen/Qwen2.5-7B-Instruct --chat) ;;
esac
if (( T % 2 == 0 )); then C=standard; else C=needle_absent; ARGS+=(--needle_absent); fi
OUT=metrics/preds_phaseAG_${S}_${C}.json
echo "=== phaseAG task $T -> $OUT ==="
.venv/bin/python -u scripts/evaluate.py "${ARGS[@]}" --langs vi tr --needle_types factual \
    --grid coarse --n_examples 50 --seed_per_cell --save_preds --out $OUT
