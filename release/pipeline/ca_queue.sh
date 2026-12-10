#!/bin/bash
# Confirmatory test A: every job once (6 in parallel); a job with a result or an opened marker is never started
# again; logs are appended. Thread limits for the 25-core container quota.
cd /root/autodl-tmp/supervisor_pilot || exit 1
PY=/root/autodl-tmp/landslide_project/.venv/torch-gpu/bin/python
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
SHA=$(sha256sum lx/CA_PREREG.json | cut -d" " -f1)
mkdir -p lx/ca/logs
echo "start $(date -u +%FT%TZ) prereg $SHA" >> lx/ca/status.log
$PY -c "import json; print('\n'.join(json.load(open('lx/ca/jobs.json'))))" > lx/ca/job_ids.txt
xargs -P 6 -I JOB bash -c "[ -f lx/ca/runs/JOB.json ] || [ -f lx/ca/opened/JOB.json ] || $PY ca_run.py --job JOB --prereg lx/CA_PREREG.json --prereg-sha256 $SHA >> lx/ca/logs/JOB.log 2>&1" < lx/ca/job_ids.txt
echo "runs $(ls lx/ca/runs | wc -l) of $(wc -l < lx/ca/job_ids.txt) $(date -u +%FT%TZ)" >> lx/ca/status.log
$PY ca_stats.py > lx/ca/stats.log 2>&1 && echo "CA_DONE $(date -u +%FT%TZ)" >> lx/ca/status.log || echo "CA_STATS_FAILED $(date -u +%FT%TZ)" >> lx/ca/status.log
