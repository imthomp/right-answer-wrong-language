#!/bin/bash
#SBATCH --time=2:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --job-name=niah_eval
#SBATCH --output=logs/%x-%j.out
#SBATCH --qos=matrix

# Usage: sbatch scripts/run_eval.sh "<extra args to scripts/evaluate.py>"
# Example (smoke): sbatch scripts/run_eval.sh "--model_id meta-llama/Llama-3.1-8B \
#                    --adapter_path models/llama3.1_finetuned --langs en zh \
#                    --needle_types factual --grid smoke --n_examples 5"

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
module load cuda/12.1.1-2gn2j4j
PY=.venv/bin/python   # invoke by path: `source activate` is shadowed by conda base
mkdir -p logs metrics

echo "--- EVAL: $@ ---"
$PY scripts/evaluate.py $@
echo "--- DONE ---"
