#!/bin/bash
# Method pilots round 2 (validation band only): every job once, 6 in parallel; jobs with a result are skipped.
cd /root/autodl-tmp/supervisor_pilot || exit 1
PY=/root/autodl-tmp/landslide_project/.venv/torch-gpu/bin/python
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p lx/mp2/logs lx/mp2/runs
echo "start $(date -u +%FT%TZ) rules $(sha256sum mp2_rules.md | cut -d' ' -f1)" >> lx/mp2/status.log
$PY -c "import json; print('\n'.join(json.load(open('lx/mp2/jobs.json'))))" > lx/mp2/job_ids.txt
xargs -P 6 -I JOB bash -c "[ -f lx/mp2/runs/JOB.json ] || $PY mp2_run.py --job JOB >> lx/mp2/logs/JOB.log 2>&1" < lx/mp2/job_ids.txt
echo "runs $(ls lx/mp2/runs | wc -l) of $(wc -l < lx/mp2/job_ids.txt) $(date -u +%FT%TZ)" >> lx/mp2/status.log
echo "MP2_DONE $(date -u +%FT%TZ)" >> lx/mp2/status.log
