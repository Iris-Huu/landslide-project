#!/bin/bash
# Step 2: run every addendum job once (3 in parallel) after the step-1 GPU queue has finished; a job with a result or
# an opened marker is never started again; logs are appended.
cd /root/autodl-tmp/supervisor_pilot || exit 1
PY=/root/autodl-tmp/landslide_project/.venv/torch-gpu/bin/python
export PYTHONWARNINGS=ignore
until grep -q STEP1_GPU_DONE lx/logs/check/status.log; do sleep 30; done
SHA=$(sha256sum lx/FT_PREREG.json | cut -d" " -f1)
mkdir -p lx/ft/logs
echo "start $(date -u +%FT%TZ) prereg $SHA" >> lx/ft/status.log
$PY -c "import json; print('\n'.join(json.load(open('lx/ft/jobs.json'))))" > lx/ft/job_ids.txt
xargs -P 3 -I JOB bash -c "[ -f lx/ft/runs/JOB.json ] || [ -f lx/ft/opened/JOB.json ] || $PY ft_run.py --job JOB --prereg lx/FT_PREREG.json --prereg-sha256 $SHA >> lx/ft/logs/JOB.log 2>&1" < lx/ft/job_ids.txt
echo "runs $(ls lx/ft/runs | wc -l) of $(wc -l < lx/ft/job_ids.txt) $(date -u +%FT%TZ)" >> lx/ft/status.log
$PY ft_stats.py >> lx/ft/stats.log 2>&1 && echo "FT_DONE $(date -u +%FT%TZ)" >> lx/ft/status.log
