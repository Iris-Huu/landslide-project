#!/bin/bash
cd /root/autodl-tmp/supervisor_pilot || exit 1
export PYTHONWARNINGS=ignore
/root/autodl-tmp/landslide_project/.venv/torch-gpu/bin/python formal_qsens.py > formal/logs/qsens.log 2>&1
