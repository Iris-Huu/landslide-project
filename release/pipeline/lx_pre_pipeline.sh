#!/bin/bash
# Longxi: everything before the freeze (no test tile is read): registry, pre-test, draft, validation dry run, stats dry run.
cd /root/autodl-tmp/supervisor_pilot || exit 1
PY=/root/autodl-tmp/landslide_project/.venv/torch-gpu/bin/python
export PYTHONWARNINGS=ignore
until grep -q LX_TRAIN_DONE lx/logs/train_status.log && grep -q retry_done lx/logs/train_status.log; do sleep 30; done
step() { echo "$1 start $(date)" >> lx/logs/pipeline.log; shift; "$@" || { echo "FAILED $* $(date)" >> lx/logs/pipeline.log; exit 1; }; }
step registry bash -c "$PY lx_registry.py > lx/logs/registry.log 2>&1"
step pretest bash -c "$PY lx_pretest.py > lx/logs/pretest.log 2>&1"
step draft bash -c "$PY lx_prereg.py --draft > lx/logs/prereg_draft.log 2>&1"
SHA=$(sha256sum lx/PREREG_DRAFT.json | cut -d" " -f1)
step valdry bash -c "$PY lx_eval.py --split val --prereg lx/PREREG_DRAFT.json --prereg-sha256 $SHA --out lx/valdry > lx/logs/valdry.log 2>&1"
step draft2 bash -c "$PY lx_prereg.py --draft --val-eval lx/valdry > lx/logs/prereg_draft2.log 2>&1"
step statsdry bash -c "$PY lx_stats.py --prereg lx/PREREG_DRAFT2.json --eval lx/valdry --val-eval lx/valdry --out lx/valdry/STATS_dry.json --dry-run > lx/logs/stats_dry.log 2>&1"
echo "PRE_PIPELINE_DONE $(date)" >> lx/logs/pipeline.log
