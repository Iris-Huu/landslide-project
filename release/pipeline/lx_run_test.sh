#!/bin/bash
# Freeze the Longxi preregistration, then open the Longxi test once and compute the preregistered statistics.
cd /root/autodl-tmp/supervisor_pilot || exit 1
PY=/root/autodl-tmp/landslide_project/.venv/torch-gpu/bin/python
export PYTHONWARNINGS=ignore
$PY lx_prereg.py --val-eval lx/valdry > lx/logs/prereg_frozen.log 2>&1 || { echo "FREEZE_FAILED $(date)" >> lx/logs/pipeline.log; exit 1; }
SHA=$(sha256sum lx/PREREGISTRATION.json | cut -d" " -f1)
echo "FROZEN $SHA $(date -u +%FT%TZ)" >> lx/logs/pipeline.log
$PY lx_eval.py --split test --prereg lx/PREREGISTRATION.json --prereg-sha256 $SHA --out lx/test > lx/logs/test_eval.log 2>&1 || { echo "TEST_EVAL_FAILED $(date)" >> lx/logs/pipeline.log; exit 1; }
echo "TEST_EVAL_DONE $(date -u +%FT%TZ)" >> lx/logs/pipeline.log
$PY lx_stats.py --prereg lx/PREREGISTRATION.json --eval lx/test --val-eval lx/valdry --out lx/test/STATS.json > lx/logs/test_stats.log 2>&1 || { echo "TEST_STATS_FAILED $(date)" >> lx/logs/pipeline.log; exit 1; }
echo "LX_TEST_DONE $(date -u +%FT%TZ)" >> lx/logs/pipeline.log
