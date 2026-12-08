#!/bin/bash
#SBATCH --time=0:40:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --job-name=niah_smoke
#SBATCH --output=logs/%x-%j.out
#SBATCH --qos=matrix

# End-to-end smoke test: Llama base + tuned, en + zh, factual, 2x2 grid, 5 examples.
# Validates: model+adapter load, cross-lingual assembly, JSON schema, plotting.
# en sanity gate: base F1 should land roughly in the inherited ballpark.

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
module load cuda/12.1.1-2gn2j4j
PY=.venv/bin/python   # invoke by path: `source activate` is shadowed by conda base
mkdir -p logs metrics

M=meta-llama/Llama-3.1-8B
A=models/llama3.1_finetuned

echo "=== BASE ==="
$PY scripts/evaluate.py --model_id $M --langs en zh --needle_types factual \
    --grid smoke --n_examples 5 --out metrics/smoke_llama_base.json

echo "=== TUNED ==="
$PY scripts/evaluate.py --model_id $M --adapter_path $A --langs en zh --needle_types factual \
    --grid smoke --n_examples 5 --out metrics/smoke_llama_tuned.json

echo "=== PLOT ==="
$PY scripts/plot_heatmap.py

echo "--- SMOKE DONE ---"
