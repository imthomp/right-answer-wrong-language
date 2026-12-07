#!/bin/bash
# Submit the full *SEM 2025 rerun (all 23 pairs, Regular + Hint prompts) for the vLLM models, plus an Aya-101 pilot.
# Times are from pilot 16091832 (BLOOMZ, 2,100 prompts in ~1.5 min of generation on one H100), giving ~70 min for 95k
# prompts; 12-13B models are allowed more. generate.py skips finished files, so a timed-out job can simply be resubmitted.
# Run from the repo root on the login node, only after the venv move is DONE (.venv-vllm must import).
set -e
GPU="--partition=cs2 --qos=cs --gres=gpu:h100:1"
HOME_HF=/home/it238/.cache/huggingface
LM_HF=/nobackup/autodelete/usr/it238/hf_lmeval
sub() { local t=$1 env=$2; shift 2; sbatch --parsable $GPU --time=$t --export=ALL,$env scripts/sem2025/run_generate.sh "$@"; }
echo bloomz  $(sub 1:30:00 HF_HOME=$HOME_HF,VLLM_ALLOW_LONG_MAX_MODEL_LEN=1,VLLM_FLASH_ATTN_VERSION=2 bigscience/bloomz-7b1 bloomz)
echo nemo    $(sub 2:00:00 HF_HOME=$LM_HF mistralai/Mistral-Nemo-Instruct-2407 mistral_nemo)
# Gemma-2: the paper says "Gemma-2 (9B)". On a 300-item pilot the BASE model is far closer to their numbers than instruct (HANDOFF 12-05).
echo gemma2  $(sub 0:45:00 HF_HOME=$LM_HF,VLLM_FLASH_ATTN_VERSION=2 google/gemma-2-9b gemma2_9b_base --dtype bfloat16)
echo aya23   $(sub 1:45:00 HF_HOME=$LM_HF CohereLabs/aya-23-8B aya23_8b)
# Aya-101 (mT5-based seq2seq, HF generate): pilot first to measure speed before the full run.
echo aya101_pilot $(sub 0:40:00 HF_HOME=$HOME_HF CohereForAI/aya-101 aya101_pilot --seq2seq --limit 300 --types Regular-Prompt --pairs en_ar ar_en en_zh zh_en)
