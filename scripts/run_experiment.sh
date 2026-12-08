#!/bin/bash
#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --job-name=squad_single
#SBATCH --output=logs/%x-%j.out
#SBATCH --qos=matrix

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

module load cuda/12.1.1-2gn2j4j

source .venv/bin/activate

mkdir -p logs data metrics models/checkpoints

MODEL_ID=$1

echo "--- STARTING JOB FOR: $MODEL_ID ---"

EPOCHS=${2:-3} 
python scripts/run_model.py --model_id "$MODEL_ID" --epochs $EPOCHS

python scripts/plot_heatmap.py

echo "--- FINISHED ---"