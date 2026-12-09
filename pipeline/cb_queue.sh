#!/bin/bash
# Confirmatory test B: every job once (6 in parallel); a job with a result or an opened marker is never started
# again; logs are appended. Thread limits for the 25-core container quota.
cd /root/autodl-tmp/supervisor_pilot || exit 1
PY=/root/autodl-tmp/landslide_project/.venv/torch-gpu/bin/python
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
SHA=$(sha256sum formal/CB_PREREG.json | cut -d" " -f1)
mkdir -p formal/cb/logs
echo "start $(date -u +%FT%TZ) prereg $SHA" >> formal/cb/status.log
$PY -c "import json; print('\n'.join(json.load(open('formal/cb/jobs.json'))))" > formal/cb/job_ids.txt
xargs -P 6 -I JOB bash -c "[ -f formal/cb/runs/JOB.json ] || [ -f formal/cb/opened/JOB.json ] || $PY cb_run.py --job JOB --prereg formal/CB_PREREG.json --prereg-sha256 $SHA >> formal/cb/logs/JOB.log 2>&1" < formal/cb/job_ids.txt
echo "runs $(ls formal/cb/runs | wc -l) of $(wc -l < formal/cb/job_ids.txt) $(date -u +%FT%TZ)" >> formal/cb/status.log
$PY cb_stats.py > formal/cb/stats.log 2>&1 && echo "CB_DONE $(date -u +%FT%TZ)" >> formal/cb/status.log || echo "CB_STATS_FAILED $(date -u +%FT%TZ)" >> formal/cb/status.log
