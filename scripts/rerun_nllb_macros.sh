#!/bin/bash
#SBATCH --job-name=RW_nllb_macros
#SBATCH --output=logs/nllb_macros_%j.out
#SBATCH --time=1:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=m9
# After rerun_nllb_srcfix.sh: rebuild the scale summary and harness table, regenerate the paper macros, run the
# number scanner, and diff old vs new macros -> metrics/nllb_srcfix_macro_diff.json. The old macros are kept as
# metrics/macros_v2_srcbug.json; git still holds the old latex/ files.
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
[[ -f metrics/macros_v2_srcbug.json ]] || cp latex/macros_v2.json metrics/macros_v2_srcbug.json
.venv/bin/python -u analysis/scale_analysis.py
.venv/bin/python -u analysis/generate_macros_v2.py
.venv/bin/python -u analysis/scan_hardcoded_numbers.py || true
.venv/bin/python -u analysis/compare_macros.py metrics/macros_v2_srcbug.json latex/macros_v2.json \
    --out metrics/nllb_srcfix_macro_diff.json
echo "MACROS DONE"
