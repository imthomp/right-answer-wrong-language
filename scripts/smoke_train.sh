#!/bin/bash
#SBATCH --job-name=niah-smoke-train
#SBATCH --output=logs/smoke_train_%j.out
#SBATCH --time=0:15:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --mem=48G
#SBATCH --qos=cs

echo "Node: $(hostname)"
export HF_HUB_OFFLINE=1

LITM=${LITM_PYTHON:-../lost-in-the-model/.venv/bin/python}
NIAH=${NIAH_PYTHON:-.venv/bin/python}

echo "=== lost-in-the-model venv ==="
$LITM -c "import torch; print('CUDA:', torch.cuda.is_available(), '| device_count:', torch.cuda.device_count())" 2>&1 | grep -v Warning | grep -v "return torch"

echo "=== needle-in-a-haystack venv ==="
$NIAH -c "import torch; print('CUDA:', torch.cuda.is_available(), '| device_count:', torch.cuda.device_count())" 2>&1 | grep -v Warning | grep -v "return torch"
