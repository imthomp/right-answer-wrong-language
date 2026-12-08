#!/bin/bash
#SBATCH --job-name=niah-phaseU
#SBATCH --output=logs/phaseU_%A_%a.out
#SBATCH --time=3:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --array=0-14

# Phase U: current instruction-tuned models on NIAH (chat template, seeded, standard + needle-absent),
# Llama-Instruct + language instruction (rerun after the double-BOS fix), and bf16 (unquantized)
# Llama base / en-SFT. Partition/QoS given on the sbatch command line.
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TORCHDYNAMO_DISABLE=1
INSTR="Answer with the exact words copied from the context, in the same language and script as the context."
MODELS=(meta-llama/Llama-3.1-8B-Instruct Qwen/Qwen2.5-7B-Instruct Qwen/Qwen3-8B google/gemma-2-9b-it mistralai/Mistral-7B-Instruct-v0.3 CohereForAI/aya-expanse-8b)
NAMES=(llama_inst qwen25_inst qwen3 gemma2_inst mistral_inst aya)
T=$SLURM_ARRAY_TASK_ID
if (( T < 12 )); then
  M=${MODELS[$((T/2))]}; N=${NAMES[$((T/2))]}
  if (( T % 2 == 0 )); then C=standard; X=(); else C=needle_absent; X=(--needle_absent); fi
  ARGS=(--model_id $M --chat "${X[@]}"); OUT=metrics/preds_phaseU_${N}_${C}.json
elif (( T == 12 )); then
  ARGS=(--model_id meta-llama/Llama-3.1-8B-Instruct --chat --instruction "$INSTR"); OUT=metrics/preds_phaseU_llama_inst_lang.json
elif (( T == 13 )); then
  ARGS=(--model_id meta-llama/Llama-3.1-8B --no_quant); OUT=metrics/preds_phaseU_llama_base_bf16.json
else
  ARGS=(--model_id meta-llama/Llama-3.1-8B --adapter_path models/llama3.1_finetuned --no_quant); OUT=metrics/preds_phaseU_llama_en_sft_bf16.json
fi
echo "=== phaseU task $T -> $OUT ==="
.venv/bin/python -u scripts/evaluate.py "${ARGS[@]}" --langs ar zh hi th de es --needle_types factual \
    --grid coarse --n_examples 50 --seed_per_cell --save_preds --out $OUT
