#!/bin/bash
# Cancel a gao-orig job once all 12 of its language logs contain "Final score" (vLLM hangs on exit).
R=/nobackup/autodelete/usr/it238/gao2025_run
declare -A KEY=([14330147]="llama-3.1-base-70b" [14330148]="llama-3.1-instruct-70b" [14330149]="qwen-2.5-instruct-72b")
while true; do
  left=0
  for j in "${!KEY[@]}"; do
    squeue -h -j $j 2>/dev/null | grep -q . || continue
    left=$((left+1)); n=0
    for l in en de es vi zh hi ar el ro ru th tr; do grep -q "Final score" $R/repo/xquad_logs_v2/2-shot/en-$l/${KEY[$j]}.log 2>/dev/null && n=$((n+1)); done
    if [ $n -eq 12 ]; then scancel $j; echo "$(date +%H:%M) cancelled $j (${KEY[$j]}) after 12/12 languages"; fi
  done
  [ $left -eq 0 ] && break
  sleep 60
done
echo "all gao runs finished"
