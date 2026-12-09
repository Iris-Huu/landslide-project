#!/bin/bash
# Step 2 dry run on the VALIDATION band only (draft addendum): 3 jobs in parallel, as the queue will run them;
# GPU memory sampled every 5 s.
cd /root/autodl-tmp/supervisor_pilot || exit 1
PY=/root/autodl-tmp/landslide_project/.venv/torch-gpu/bin/python
export PYTHONWARNINGS=ignore
SHA=$(sha256sum lx/FT_PREREG_DRAFT.json | cut -d" " -f1)
mkdir -p lx/ft/dry/logs
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> lx/ft/dry/logs/gpumem.txt; sleep 5; done ) &
MON=$!
echo "start $(date -u +%FT%TZ) draft $SHA" >> lx/ft/dry/logs/status.log
printf "%s\n" ft_DL_B_s17_k1d0 ft_SF_B_s17_k16 scratch_DL_s17_k16 | \
  xargs -P 3 -I JOB bash -c "$PY ft_run.py --job JOB --prereg lx/FT_PREREG_DRAFT.json --prereg-sha256 $SHA --dry-run > lx/ft/dry/logs/JOB.log 2>&1"
kill $MON
echo "DRY_DONE $(date -u +%FT%TZ) peak_MiB $(sort -n lx/ft/dry/logs/gpumem.txt | tail -1) runs $(ls lx/ft/dry/runs 2>/dev/null | wc -l)" >> lx/ft/dry/logs/status.log
