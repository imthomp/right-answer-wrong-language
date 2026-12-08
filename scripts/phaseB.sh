#!/bin/bash
#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --job-name=niah_phaseB
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --qos=matrix
#SBATCH --array=0-6

# Phase B (RQ2): cross-lingual sweep — English question, L-language haystack.
# Tests whether English-SQuAD-tuned adapters transfer retrieval cross-lingually.
# Coarse grid (3 lengths x 3 depths = 9 cells), all 8 XQuAD languages, factual needle.
# Array layout (7 tasks):
#   0 = Llama base      3 = Gemma base      6 = aya base (no tuned)
#   1 = Llama tuned     4 = Gemma tuned
#   2 = Mistral base    5 = Mistral tuned
# Qwen 32B submitted separately (scripts/phaseB_qwen.sh) due to higher GPU memory / time.
# sbatch scripts/phaseB.sh

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
module load cuda/12.1.1-2gn2j4j
PY=.venv/bin/python
mkdir -p logs metrics

LANGS="en ar zh hi th de es ru"

# parallel arrays: index -> (model_id, adapter_path or "")
MODELS=(
    meta-llama/Llama-3.1-8B      # 0 base
    meta-llama/Llama-3.1-8B      # 1 tuned
    mistralai/Mistral-7B-v0.1    # 2 base
    google/gemma-7b              # 3 base
    mistralai/Mistral-7B-v0.1    # 4 tuned — note: order matches adapter list below
    google/gemma-7b              # 5 tuned
    CohereForAI/aya-expanse-8b   # 6 base
)
ADAPTERS=(
    ""
    models/llama3.1_finetuned
    ""
    ""
    models/Mistral-7B-v0.1_finetuned
    models/gemma-7b_finetuned
    ""
)

M=${MODELS[$SLURM_ARRAY_TASK_ID]}
A=${ADAPTERS[$SLURM_ARRAY_TASK_ID]}

if [[ -z "$A" ]]; then
    echo "=== $M BASE (cross-lingual, coarse) ==="
    $PY scripts/evaluate.py --model_id "$M" \
        --langs $LANGS --needle_types factual \
        --grid coarse --n_examples 10 --question_lang en
else
    echo "=== $M TUNED (cross-lingual, coarse) ==="
    $PY scripts/evaluate.py --model_id "$M" --adapter_path "$A" \
        --langs $LANGS --needle_types factual \
        --grid coarse --n_examples 10 --question_lang en
fi

echo "--- PHASE B task $SLURM_ARRAY_TASK_ID ($M) DONE ---"
