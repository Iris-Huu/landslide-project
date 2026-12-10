#!/bin/bash
# After training: full registry, pre-test for all models, X1 evaluation, draft preregistration and a full
# dry run of evaluation + statistics on the 71 validation tiles. No test tile is read here.
cd /root/autodl-tmp/supervisor_pilot || exit 1
PY=/root/autodl-tmp/landslide_project/.venv/torch-gpu/bin/python
export PYTHONWARNINGS=ignore
until grep -q FORMAL_TRAIN_DONE formal/logs/train_status.log; do sleep 20; done
until grep -q PRETEST_STUDENT_DONE formal/logs/pretest_student.log 2>/dev/null; do sleep 20; done
$PY formal_registry.py > formal/logs/registry.log 2>&1 || { echo REGISTRY_FAILED > formal/logs/prepare_status.log; exit 1; }
$PY formal_pretest.py > formal/logs/pretest_all.log 2>&1 || { echo PRETEST_FAILED > formal/logs/prepare_status.log; exit 1; }
$PY x1_eval.py formal/x1_eval.json > formal/logs/x1_eval.log 2>&1 || echo X1_FAILED >> formal/logs/prepare_status.log
rm -f formal/PREREG_DRAFT.json
$PY formal_prereg.py formal/PREREG_DRAFT.json > formal/logs/prereg_draft.log 2>&1 || { echo PREREG_DRAFT_FAILED >> formal/logs/prepare_status.log; exit 1; }
SHA=$(sha256sum formal/PREREG_DRAFT.json | cut -d' ' -f1)
rm -rf formal/valdry
$PY formal_test_eval.py --split val --prereg formal/PREREG_DRAFT.json --prereg-sha256 $SHA --out formal/valdry > formal/logs/valdry_eval.log 2>&1 || { echo VALDRY_EVAL_FAILED >> formal/logs/prepare_status.log; exit 1; }
$PY formal_stats.py --prereg formal/PREREG_DRAFT.json --eval formal/valdry --out formal/valdry/STATS.json > formal/logs/valdry_stats.log 2>&1 || { echo VALDRY_STATS_FAILED >> formal/logs/prepare_status.log; exit 1; }
echo PREPARE_DONE >> formal/logs/prepare_status.log
