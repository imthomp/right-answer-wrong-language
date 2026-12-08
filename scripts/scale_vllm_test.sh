#!/bin/bash
#SBATCH --job-name=niah-vllm-test
#SBATCH --output=logs/vllm_test_%j.out
#SBATCH --time=2:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=dw,dwmatrix
#SBATCH --qos=matrix
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
       HF_DATASETS_TRUST_REMOTE_CODE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
PY=.venv-vllm/bin/python
COMMON=(--include_path harness_tasks/mlqa_sa --gen_kwargs max_gen_toks=256 --log_samples --batch_size auto)
# 1) equivalence: stock vs companion, 300 items, vLLM
for T in mlqa_ar_en mlqa_sa_ar_en; do
  SECONDS=0
  $PY -m lm_eval --model vllm --model_args pretrained=Qwen/Qwen2.5-7B-Instruct,dtype=bfloat16,gpu_memory_utilization=0.85,max_model_len=8192 \
    --tasks $T --limit 300 "${COMMON[@]}" --output_path results_scale/vcheck_$T
  echo "TIMING $T: ${SECONDS}s"
done
# 2) one full task on a small model, timed
SECONDS=0
$PY -m lm_eval --model vllm --model_args pretrained=Qwen/Qwen2.5-1.5B-Instruct,dtype=bfloat16,gpu_memory_utilization=0.85,max_model_len=8192 \
  --tasks mlqa_sa_ar_en "${COMMON[@]}" --output_path results_scale/vtime_qwen25_1p5b_inst
echo "TIMING full mlqa_sa_ar_en 1.5B: ${SECONDS}s"
# 3) load-and-run smoke for each unusual architecture (10 items)
for M in "Qwen/Qwen3-4B|,enable_thinking=False|1" "google/gemma-3-4b-it||1" "microsoft/Phi-4-mini-instruct||1" "allenai/OLMo-2-1124-7B-Instruct||0" "google/gemma-2-2b||0" "CohereLabs/aya-expanse-8b||1" "mistralai/Mistral-Nemo-Instruct-2407||1"; do
  IFS='|' read -r MODEL EXTRA CHAT <<< "$M"; FL=(); [[ $CHAT == 1 ]] && FL+=(--apply_chat_template)
  if $PY -m lm_eval --model vllm --model_args "pretrained=$MODEL,dtype=bfloat16,gpu_memory_utilization=0.85,max_model_len=8192$EXTRA" \
      --tasks mlqa_sa_ar_en --limit 10 "${COMMON[@]}" "${FL[@]}" --output_path results_scale/vsmoke > logs/vsmoke_$$.log 2>&1; then
    echo "SMOKE OK $MODEL"; else echo "SMOKE FAIL $MODEL"; tail -5 logs/vsmoke_$$.log; fi
done
