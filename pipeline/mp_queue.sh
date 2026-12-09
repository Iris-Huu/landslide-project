#!/bin/bash
# Method pilots (validation band only): run every job once, 6 in parallel; jobs with a result are skipped.
cd /root/autodl-tmp/supervisor_pilot || exit 1
PY=/root/autodl-tmp/landslide_project/.venv/torch-gpu/bin/python
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p lx/mp/logs lx/mp/runs
echo "start $(date -u +%FT%TZ) rules $(sha256sum mp_rules.md | cut -d' ' -f1)" >> lx/mp/status.log
$PY -c "import json; print('\n'.join(json.load(open('lx/mp/jobs.json'))))" > lx/mp/job_ids.txt
xargs -P 6 -I JOB bash -c "[ -f lx/mp/runs/JOB.json ] || $PY mp_run.py --job JOB >> lx/mp/logs/JOB.log 2>&1" < lx/mp/job_ids.txt
echo "runs $(ls lx/mp/runs | wc -l) of $(wc -l < lx/mp/job_ids.txt) $(date -u +%FT%TZ)" >> lx/mp/status.log
echo "MP_DONE $(date -u +%FT%TZ)" >> lx/mp/status.log
