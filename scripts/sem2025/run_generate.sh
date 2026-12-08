#!/bin/bash
#SBATCH --job-name=RW_sem_gen
#SBATCH --output=logs/sem_gen_%j.out
#SBATCH --time=0:40:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
# Rerun of Gorodissky et al. (*SEM 2025) in-context results; args are passed through to generate.py.
# GPU: vLLM 0.11 has no kernels for P100 (Pascal) nodes, and cs2's H100s advertise no "hopper" feature, so request the
# GPU at submission, e.g. --partition=cs2 --qos=cs --gres=gpu:h100:1 (what worked on 2026-12-05).
# Env: HF_HOME (model cache; default ~/.cache/huggingface). Example:
#   (BLOOMZ: add VLLM_ALLOW_LONG_MAX_MODEL_LEN=1, since its ALiBi positions allow the 2074-token window their HF run used,
#    and VLLM_FLASH_ATTN_VERSION=2, since FlashAttention 3 does not support ALiBi)
#   HF_HOME=... sbatch scripts/sem2025/run_generate.sh bigscience/bloomz-7b1 bloomz --limit 200 --pairs en_ar ar_en
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"; [[ -f pyproject.toml ]] || cd ../..
SCR=/nobackup/autodelete/usr/it238/raww_scratch
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn \
       TORCHINDUCTOR_CACHE_DIR=$SCR/inductor_${SLURM_JOB_ID:-$$} VLLM_CACHE_ROOT=$SCR/vllm_cache_${SLURM_JOB_ID:-$$}
trap 'rm -rf "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"' EXIT
.venv-vllm/bin/python -u scripts/sem2025/generate.py "$@"
