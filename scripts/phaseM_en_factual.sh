#!/bin/bash
#SBATCH --partition=cs
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2
#SBATCH --time=4:00:00
#SBATCH --job-name=en_factual_niah
#SBATCH --output=logs/phaseM_en_factual_%j.out

export HF_HUB_OFFLINE=1
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script

# Run en-factual needle control: English-translated XQuAD answers inserted into
# foreign-language haystacks. Tests whether factual needle degradation is due to
# the foreign-script span text rather than question-answer pair difficulty.
# Uses en-SFT baseline (the model that already handles template needles at ceiling).

.venv/bin/python scripts/eval_en_factual.py \
    --model_id meta-llama/Llama-3.1-8B \
    --adapter_path models/llama3.1_finetuned \
    --langs ar zh hi th \
    --grid coarse \
    --n_examples 50 \
    --out metrics/Llama-3.1-8B_en_sft_eval_en_factual_phaseM.json

echo "Done."
