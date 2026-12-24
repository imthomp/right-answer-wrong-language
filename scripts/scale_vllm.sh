#!/bin/bash
#SBATCH --job-name=RW_vllm
#SBATCH --output=logs/vllm_%A_%a.out
#SBATCH --time=8:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64G

# At-scale study with lm-evaluation-harness 0.4.13, vLLM backend (.venv-vllm: vllm 0.11.0, torch 2.8,
# transformers 4.57.1, datasets 3.6). Stock and companion tasks give identical generations and native F1
# under vLLM (300/300, job 14044459). Generation capped at 256 new tokens, which is lm-eval's default for
# the vLLM backend (set explicitly; the HF backend's default is larger). TASKS: mlqa_sa | mlqa_sa_rev | xor_rc | afriqa_sa.
# Index = line of scripts/scale_configs.tsv (comments excluded). OUTTAG (optional) names the output directory.
# FEWSHOT (optional): number of in-context demonstrations (see below).
# NOTE: .venv-vllm's opencv bundles OpenSSL 1.1.1k, which fails the FIPS self-test on this cluster;
# its libcrypto/libssl are symlinked to /usr/lib64 (originals kept as *.bundled-bak).
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
       HF_DATASETS_TRUST_REMOTE_CODE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
TASKS=${TASKS:-mlqa_sa}
INC=harness_tasks/mlqa_sa; [[ "$TASKS" == xor_rc ]] && INC=harness_tasks/xor_rc
[[ "$TASKS" == afriqa_sa* ]] && INC=harness_tasks/afriqa_sa   # AfriQA: TASKS=afriqa_sa[,stock afriqa_<lang>_prompt_1 ...]
LINE=$(grep -v '^#' scripts/scale_configs.tsv | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
IFS=$'\t' read -r NAME MODEL CHAT EXTRA <<< "$LINE"
FLAGS=(); [[ "$CHAT" == 1 ]] && FLAGS+=(--apply_chat_template)
# FEWSHOT=k (optional): k demonstrations from the task's validation split (same language pair, gold spans in the
# passage's language), lm-eval's default sampler seed; chat models get them as earlier turns.
if [[ -n "$FEWSHOT" ]]; then FLAGS+=(--num_fewshot "$FEWSHOT"); [[ "$CHAT" == 1 ]] && FLAGS+=(--fewshot_as_multiturn); fi
MAXLEN=8192; [[ "$MODEL" == *OLMo-2* ]] && MAXLEN=4096        # OLMo-2 context window is 4096
# Gemma-2 uses tanh logit soft-capping, which the FlashAttention build picked on some nodes lacks
[[ "$MODEL" == google/gemma-2* ]] && export VLLM_ATTENTION_BACKEND=TRITON_ATTN
OUT=results_scale/${OUTTAG:-$TASKS}_$NAME
if ls $OUT/*/results_*.json >/dev/null 2>&1; then echo "already done: $OUT"; exit 0; fi
echo "=== vllm $TASKS: $NAME ($MODEL, chat=$CHAT) ==="
.venv-vllm/bin/python -m lm_eval --model vllm \
  --model_args "pretrained=$MODEL,dtype=bfloat16,gpu_memory_utilization=0.85,max_model_len=$MAXLEN$EXTRA" \
  --tasks $TASKS --include_path $INC --batch_size auto --gen_kwargs max_gen_toks=256 --log_samples \
  "${FLAGS[@]}" --output_path $OUT
echo "vllm $TASKS $NAME done."
