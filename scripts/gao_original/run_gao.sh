#!/bin/bash
#SBATCH --job-name=gao-orig
#SBATCH --output=/nobackup/autodelete/usr/it238/gao2025_run/logs/gao_%A_%a.out
#SBATCH --time=6:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --mem=200G
#SBATCH --cpus-per-task=8
# Run Gao et al.'s released test_xquad_{v1,v2}.py UNMODIFIED (2-shot, en context, all 12 question languages)
# to check our reimplementation (scripts/reproduce_xmrc.py). Args via env: M (their model key), S (size), V (v1|v2).
set -e
cd /nobackup/autodelete/usr/it238/gao2025_run/repo
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=fork \
       TORCHINDUCTOR_CACHE_DIR=/nobackup/autodelete/usr/it238/raww_scratch/ind_$SLURM_JOB_ID VLLM_CACHE_ROOT=/nobackup/autodelete/usr/it238/raww_scratch/vc_$SLURM_JOB_ID
trap 'rm -rf "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"' EXIT   # per-job caches on nobackup scratch, removed at exit
for lang in en de es vi zh hi ar el ro ru th tr; do mkdir -p xquad_logs_${V}/2-shot/en-${lang}; done
echo "=== $M $S $V on $(hostname), GPUs $CUDA_VISIBLE_DEVICES ==="
/home/it238/projects/right-answer-wrong-language/.venv-vllm/bin/python test_xquad_${V}.py $M $S "en" "en de es vi zh hi ar el ro ru th tr" a100 2 n
echo "done $M $S $V"
