#!/bin/bash
# Second dry run on the 71 validation tiles after adding the sensitivity analyses. No test tile is read here.
cd /root/autodl-tmp/supervisor_pilot || exit 1
PY=/root/autodl-tmp/landslide_project/.venv/torch-gpu/bin/python
export PYTHONWARNINGS=ignore
until grep -q QSENS_DONE formal/logs/qsens.log; do sleep 15; done
rm -f formal/PREREG_DRAFT2.json
$PY formal_prereg.py formal/PREREG_DRAFT2.json > formal/logs/prereg_draft2.log 2>&1 || { echo PREREG_DRAFT2_FAILED > formal/logs/prepare2_status.log; exit 1; }
SHA=$(sha256sum formal/PREREG_DRAFT2.json | cut -d" " -f1)
rm -rf formal/valdry2
$PY formal_test_eval.py --split val --prereg formal/PREREG_DRAFT2.json --prereg-sha256 $SHA --out formal/valdry2 > formal/logs/valdry2_eval.log 2>&1 || { echo VALDRY2_EVAL_FAILED > formal/logs/prepare2_status.log; exit 1; }
$PY formal_stats.py --prereg formal/PREREG_DRAFT2.json --eval formal/valdry2 --val-eval formal/valdry2 --out formal/valdry2/STATS.json > formal/logs/valdry2_stats.log 2>&1 || { echo VALDRY2_STATS_FAILED > formal/logs/prepare2_status.log; exit 1; }
echo PREPARE2_DONE > formal/logs/prepare2_status.log
