#!/bin/bash
# One-shot test evaluation under the frozen preregistration, then the preregistered statistics.
# usage: bash formal_run_test.sh <sha256 of formal/PREREGISTRATION.json>
cd /root/autodl-tmp/supervisor_pilot || exit 1
PY=/root/autodl-tmp/landslide_project/.venv/torch-gpu/bin/python
export PYTHONWARNINGS=ignore
SHA=$1
$PY formal_test_eval.py --split test --prereg formal/PREREGISTRATION.json --prereg-sha256 $SHA --out formal/test >> formal/logs/test_eval.log 2>&1 || { echo TEST_EVAL_FAILED > formal/logs/test_status.log; exit 1; }
$PY formal_stats.py --prereg formal/PREREGISTRATION.json --eval formal/test --val-eval formal/valdry3 --out formal/test/STATS.json >> formal/logs/test_stats.log 2>&1 || { echo TEST_STATS_FAILED > formal/logs/test_status.log; exit 1; }
echo TEST_DONE > formal/logs/test_status.log
