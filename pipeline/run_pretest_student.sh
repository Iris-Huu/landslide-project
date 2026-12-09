#!/bin/bash
cd /root/autodl-tmp/supervisor_pilot || exit 1
PY=/root/autodl-tmp/landslide_project/.venv/torch-gpu/bin/python
export PYTHONWARNINGS=ignore
PARTIAL=1 $PY formal_registry.py > formal/logs/registry_partial.log 2>&1
$PY formal_pretest.py --families E2_DL_student,E2_SF > formal/logs/pretest_student.log 2>&1
echo PRETEST_STUDENT_DONE >> formal/logs/pretest_student.log
