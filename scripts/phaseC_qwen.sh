#!/bin/bash
#SBATCH --time=8:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --mem=128G
#SBATCH --job-name=niah_phaseC_qwen
#SBATCH --output=logs/%x-%j.out
#SBATCH --qos=matrix

# Phase C addition: needle-type ablation for Qwen2.5-32B-Instruct.
# Tests whether Qwen's strong Thai (th=80) and Arabic (ar=56) cross-lingual
# performance holds for factual needles (real target-language content) vs
# synthetic templates (which are English regardless of haystack language).
# sbatch scripts/phaseC_qwen.sh

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
module load cuda/12.1.1-2gn2j4j
PY=.venv/bin/python
mkdir -p logs metrics

echo "=== Qwen2.5-32B BASE (needle ablation, chat) ==="
$PY scripts/evaluate.py --model_id Qwen/Qwen2.5-32B-Instruct \
    --langs en zh ar de \
    --needle_types factual numeric temporal named_entity code \
    --grid coarse --n_examples 5 --question_lang en --chat \
    --out metrics/Qwen2.5-32B-Instruct_base_phaseC.json

echo "--- PHASE C Qwen DONE ---"
