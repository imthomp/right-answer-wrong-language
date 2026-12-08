#!/bin/bash
#SBATCH --job-name=niah-judge-r4
#SBATCH --output=logs/judge_r4_%j.out
#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --mem=320G
#SBATCH --cpus-per-task=8
# Independent LLM-judge check of the harness and Gao et al. 'fair' scores (analysis/judge_round4.py).
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HOME=/nobackup/autodelete/usr/it238/hf_lmeval HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
       HF_DATASETS_TRUST_REMOTE_CODE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
.venv-vllm/bin/python -u analysis/judge_round4.py
