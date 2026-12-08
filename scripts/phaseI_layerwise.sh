#!/bin/bash
#SBATCH --job-name=niah-phaseI-layerwise
#SBATCH --output=logs/phaseI_layerwise_%j.out
#SBATCH --time=1:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --partition=cs
#SBATCH --mem=32G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2

# Phase I: layer-wise LoRA weight-delta analysis (CPU only — no GPU needed).
# Run AFTER phaseI_llama_reverse.sh so hi-SFT and th-SFT adapters exist.
# Produces metrics/lora_delta_layerwise.json and figures/fig8_layerwise.png.
# Answers: do ar/zh/hi/th-SFT modify different layers than en-SFT?

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1

.venv/bin/python analysis/lora_delta_layerwise.py

echo "Layer-wise analysis done."
