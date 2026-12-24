#!/bin/bash
#SBATCH --job-name=niah-vllm-large
#SBATCH --output=logs/vllm_large_%A_%a.out
#SBATCH --time=8:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --mem=200G
#SBATCH --cpus-per-task=16

# Larger-model extension of the at-scale study: identical to scale_vllm.sh (lm-evaluation-harness 0.4.13,
# vLLM backend, bf16, max_model_len 8192, max_gen_toks 256, greedy) except tensor parallelism. Index = line
# of scripts/scale_configs_large.tsv (comments excluded); submit with --gres matching its tensor_parallel
# column. TASKS: mlqa_sa | mlqa_sa_cb. CONFIGS: config file (default scripts/scale_configs_large.tsv). Weights for these models live in the nobackup cache.
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HOME=/nobackup/autodelete/usr/it238/hf_lmeval HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
       HF_DATASETS_TRUST_REMOTE_CODE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
TASKS=${TASKS:-mlqa_sa}
# per-job compile caches: concurrent vLLM jobs on one node otherwise collide ("Inductor cache lookup failed")
export TORCHINDUCTOR_CACHE_DIR=/nobackup/autodelete/usr/it238/raww_scratch/inductor_${SLURM_JOB_ID:-$$} VLLM_CACHE_ROOT=/nobackup/autodelete/usr/it238/raww_scratch/vllm_cache_${SLURM_JOB_ID:-$$}
trap 'rm -rf "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"' EXIT
LINE=$(grep -v '^#' "${CONFIGS:-scripts/scale_configs_large.tsv}" |sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
IFS=$'\t' read -r NAME MODEL CHAT TP <<< "$LINE"
FLAGS=(); [[ "$CHAT" == 1 ]] && FLAGS+=(--apply_chat_template)
OUT=results_scale/${TASKS}_$NAME
if ls $OUT/*/results_*.json >/dev/null 2>&1; then echo "already done: $OUT"; exit 0; fi
echo "=== vllm-large $TASKS: $NAME ($MODEL, chat=$CHAT, tp=$TP) ==="
.venv-vllm/bin/python -m lm_eval --model vllm \
  --model_args "pretrained=$MODEL,dtype=bfloat16,gpu_memory_utilization=0.85,max_model_len=8192,tensor_parallel_size=$TP" \
  --tasks $TASKS --include_path harness_tasks/mlqa_sa --batch_size auto --gen_kwargs max_gen_toks=256 --log_samples \
  "${FLAGS[@]}" --output_path $OUT
echo "vllm-large $TASKS $NAME done."
