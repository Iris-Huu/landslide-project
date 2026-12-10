#!/bin/bash
# Second dry run on the 71 validation tiles after adding the sensitivity analyses. No test tile is read here.
cd /root/autodl-tmp/supervisor_pilot || exit 1
PY=/root/autodl-tmp/landslide_project/.venv/torch-gpu/bin/python
export PYTHONWARNINGS=ignore

rm -f formal/PREREG_DRAFT3.json
$PY formal_prereg.py formal/PREREG_DRAFT3.json > formal/logs/prereg_draft3.log 2>&1 || { echo PREREG_DRAFT3_FAILED > formal/logs/prepare3_status.log; exit 1; }
SHA=$(sha256sum formal/PREREG_DRAFT3.json | cut -d" " -f1)
rm -rf formal/valdry3
$PY formal_test_eval.py --split val --prereg formal/PREREG_DRAFT3.json --prereg-sha256 $SHA --out formal/valdry3 > formal/logs/valdry3_eval.log 2>&1 || { echo VALDRY3_EVAL_FAILED > formal/logs/prepare3_status.log; exit 1; }
$PY formal_stats.py --prereg formal/PREREG_DRAFT3.json --eval formal/valdry3 --val-eval formal/valdry3 --out formal/valdry3/STATS.json > formal/logs/valdry3_stats.log 2>&1 || { echo VALDRY3_STATS_FAILED > formal/logs/prepare3_status.log; exit 1; }
echo PREPARE3_DONE > formal/logs/prepare3_status.log
