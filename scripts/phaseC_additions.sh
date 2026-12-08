#!/bin/bash
#SBATCH --time=6:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --job-name=niah_phaseC_add
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --qos=matrix
#SBATCH --array=0-1

# Phase C additions: needle-type ablation for aya and Llama base.
# Aya: tests whether multilingual pretraining helps factual cross-lingual retrieval
#   specifically (vs synthetic templates which are English regardless of haystack lang).
# Llama base: establishes that the factual/template split is not SFT-induced.
# Array layout:
#   0 = aya-expanse-8b base (chat template)
#   1 = Llama-3.1-8B base (raw prompt)
# Qwen 32B needle ablation submitted separately (scripts/phaseC_qwen.sh) due to 4-GPU req.
# sbatch scripts/phaseC_additions.sh

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
module load cuda/12.1.1-2gn2j4j
PY=.venv/bin/python
mkdir -p logs metrics

LANGS="en zh ar de"
NEEDLE_TYPES="factual numeric temporal named_entity code"

MODELS=(CohereForAI/aya-expanse-8b meta-llama/Llama-3.1-8B)
SLUGS=(aya-expanse-8b_base_phaseC Llama-3.1-8B_base_phaseC)
CHAT=(1 0)

M=${MODELS[$SLURM_ARRAY_TASK_ID]}
OUT="metrics/${SLUGS[$SLURM_ARRAY_TASK_ID]}.json"

if [[ ${CHAT[$SLURM_ARRAY_TASK_ID]} -eq 1 ]]; then
    echo "=== $M BASE (needle ablation, chat) -> $OUT ==="
    $PY scripts/evaluate.py --model_id "$M" \
        --langs $LANGS --needle_types $NEEDLE_TYPES \
        --grid coarse --n_examples 10 --question_lang en --chat \
        --out "$OUT"
else
    echo "=== $M BASE (needle ablation, raw) -> $OUT ==="
    $PY scripts/evaluate.py --model_id "$M" \
        --langs $LANGS --needle_types $NEEDLE_TYPES \
        --grid coarse --n_examples 10 --question_lang en \
        --out "$OUT"
fi

echo "--- PHASE C addition task $SLURM_ARRAY_TASK_ID ($M) DONE ---"
