#!/bin/bash
#SBATCH --time=4:00:00   # 4 hours per model is plenty
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --job-name=squad_single
#SBATCH --output=logs/%x-%j.out  # %x=jobname, %j=jobid
#SBATCH --qos=matrix

# --- OFFLINE MODE ---
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# Load modules
module load python/3.10
module load cuda/12.2

# Activate env
source .venv/bin/activate

# Ensure directories exist
mkdir -p logs data metrics models/checkpoints

# MODEL_ID passed as the first argument to sbatch script
MODEL_ID=$1

echo "--- STARTING JOB FOR: $MODEL_ID ---"

# 1. Run the Training & Heatmap Eval
EPOCHS=${2:-3} 
python run_model.py --model_id "$MODEL_ID" --epochs $EPOCHS

# 2. Generate Plot (It will just plot whatever results exist so far)
python plot_heatmap.py

echo "--- FINISHED ---"