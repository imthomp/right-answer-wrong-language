#!/bin/bash
#SBATCH --time=8:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --job-name=squad_final
#SBATCH --output=squad_final-%j.out

# --- OFFLINE MODE ---
# This forces Hugging Face to use the cache we built in setup.py
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# Load modules
module load python/3.10
module load cuda/12.2

# Activate env
source .venv/bin/activate

mkdir -p logs data metrics models/checkpoints

echo "Starting SQuAD Final Project Run (Offline Mode)..."
python main.py

echo "Generating Visualizations..."
python plot_heatmap.py

echo "Experiment Complete."