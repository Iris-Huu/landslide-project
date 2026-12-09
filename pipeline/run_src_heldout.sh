#!/bin/bash
cd /root/autodl-tmp/supervisor_pilot || exit 1
export PYTHONWARNINGS=ignore
/root/autodl-tmp/landslide_project/.venv/torch-gpu/bin/python src_heldout.py formal/src_heldout.json > formal/logs/src_heldout.log 2>&1
