#!/bin/bash
# Step 2b: run every A-control job once (3 in parallel); a job with a result or an opened marker is never started
# again; logs are appended. Thread limits as in the step-2 restart (25-core container quota).
cd /root/autodl-tmp/supervisor_pilot || exit 1
PY=/root/autodl-tmp/landslide_project/.venv/torch-gpu/bin/python
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
SHA=$(sha256sum lx/FTA_PREREG.json | cut -d" " -f1)
mkdir -p lx/fta/logs
echo "start $(date -u +%FT%TZ) prereg $SHA" >> lx/fta/status.log
$PY -c "import json; print('\n'.join(json.load(open('lx/fta/jobs.json'))))" > lx/fta/job_ids.txt
xargs -P 3 -I JOB bash -c "[ -f lx/fta/runs/JOB.json ] || [ -f lx/fta/opened/JOB.json ] || $PY fta_run.py --job JOB --prereg lx/FTA_PREREG.json --prereg-sha256 $SHA >> lx/fta/logs/JOB.log 2>&1" < lx/fta/job_ids.txt
echo "runs $(ls lx/fta/runs | wc -l) of $(wc -l < lx/fta/job_ids.txt) $(date -u +%FT%TZ)" >> lx/fta/status.log
$PY fta_stats.py >> lx/fta/stats.log 2>&1 && echo "FTA_DONE $(date -u +%FT%TZ)" >> lx/fta/status.log
