#!/bin/bash
#SBATCH --job-name=niah-xmrc
#SBATCH --output=logs/xmrc_%j.out
#SBATCH --time=8:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --mem=128G
# Reproduce arXiv 2504.10906 en-x xMRC + script-aware score. Args: MODEL NAME SIZE TP [v1]; env PROMPT_SIZE=8b builds
# the prompt their code gives that size (e.g. the English-answer prompt for a 70B model)
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
if [[ "$1" == *gemma-2* ]]; then export VLLM_ATTENTION_BACKEND=TRITON_ATTN; fi   # Gemma-2 logit soft-capping
.venv-vllm/bin/python -u scripts/reproduce_xmrc.py --model $1 --name $2 --size $3 --tp $4 --version ${5:-v2} ${PROMPT_SIZE:+--prompt_size $PROMPT_SIZE} ${FORCE_LARGE:+--force_large_prompt} --out metrics/xmrc_$2-$3${5:+-$5}${PROMPT_SIZE:+-p$PROMPT_SIZE}${FORCE_LARGE:+L}.json
