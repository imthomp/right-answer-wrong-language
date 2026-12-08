#!/bin/bash
#SBATCH --job-name=niah-scale
#SBATCH --output=logs/scale_%A_%a.out
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs,cs2
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2

# At-scale study: lm-evaluation-harness 0.4.13 (unmodified, .venv-lmeval with datasets 3.6) on MLQA
# English-question pairs, via the script-aware companion tasks in harness_tasks/mlqa_sa, which keep the
# stock prompt, generation and native metric and add f1_sa / exact_match_sa / english_output.
# Generation capped at 256 new tokens (--gen_kwargs; stock default 2048 only matters for answers
# longer than that without a newline: max 179 tokens over 300 check items). TASKS=mlqa_sa | mlqa_sa_rev.
# Task index = line in scripts/scale_configs.tsv (comments excluded). Index "check" = equivalence test.
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
       HF_DATASETS_TRUST_REMOTE_CODE=1 TOKENIZERS_PARALLELISM=false
PY=.venv-lmeval/bin/python
INC=harness_tasks/mlqa_sa

if [[ "$1" == "check" ]]; then
  # stock mlqa_ar_en vs companion mlqa_sa_ar_en on the same 300 items: generations must be identical
  for T in mlqa_ar_en mlqa_sa_ar_en; do
    $PY -m lm_eval --model hf --model_args pretrained=Qwen/Qwen2.5-7B-Instruct,dtype=bfloat16 \
      --tasks $T --include_path $INC --limit 300 --batch_size 16 --log_samples \
      --output_path results_scale/check_$T
  done
  exit 0
fi

LINE=$(grep -v '^#' scripts/scale_configs.tsv | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
IFS=$'\t' read -r NAME MODEL CHAT EXTRA <<< "$LINE"
FLAGS=()
# --batch_size auto falls back to 1 for generate_until (one generate call per request), so set it:
BS=32; [[ "$MODEL" =~ (14B|12b|12B|Nemo) ]] && BS=16
[[ "$CHAT" == 1 ]] && FLAGS+=(--apply_chat_template)
echo "=== scale: $NAME ($MODEL, chat=$CHAT) ==="
$PY -m lm_eval --model hf --model_args "pretrained=$MODEL,dtype=bfloat16$EXTRA" \
  --tasks ${TASKS:-mlqa_sa} --include_path $INC --batch_size $BS --gen_kwargs max_gen_toks=256 --log_samples \
  "${FLAGS[@]}" --output_path results_scale/${TASKS:-mlqa_sa}_$NAME
echo "scale $NAME done."
