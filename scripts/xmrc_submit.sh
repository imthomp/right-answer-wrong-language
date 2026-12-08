#!/bin/bash
# Submit Gao et al. reproduction runs (both prompt versions) for configs whose model is cached and
# whose outputs do not exist yet. Usage: scripts/xmrc_submit.sh [pattern]
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"; [[ -f pyproject.toml ]] || cd ..   # sbatch runs a spooled copy of this script
HUB="${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub"
grep -v '^#' scripts/xmrc_configs.tsv | grep -- "${1:-.}" | while IFS=$'\t' read -r MODEL NAME SIZE G; do
  # ready = snapshot exists and, for models fetched by the XMRC download, the download finished
  # (a snapshot directory appears as soon as a download starts)
  [[ -d $HUB/models--${MODEL/\//--}/snapshots ]] || { echo "not cached: $MODEL"; continue; }
  if sed -n '/^XMRC_MODELS/,/^]/p' scripts/download_scale_models.py | grep -q "\"$MODEL\""; then
    grep -q "^done $MODEL\$" logs/download_xmrc_models.log 2>/dev/null || { echo "downloading: $MODEL"; continue; }
  fi
  for V in v2 v1; do
    OUT=metrics/xmrc_$NAME-$SIZE$([[ $V == v1 ]] && echo -v1).json
    [[ -f $OUT ]] && continue
    JN=xmrc_$NAME-$SIZE-$V
    squeue -u $USER -h -o "%j" | grep -qx "$JN" && continue   # already queued or running
    VARG=$([[ $V == v1 ]] && echo v1)   # xmrc.sh: no 5th argument = v2 (output without suffix)
    J=$(sbatch --parsable --job-name=$JN --qos=cs --partition=cs,cs2 --gpus=$G --mem=$((G * 64 + 64))G --cpus-per-task=4 \
        scripts/xmrc.sh $MODEL $NAME $SIZE $G $VARG)
    echo "$J $MODEL $V"
  done
done
