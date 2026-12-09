#!/bin/bash
# Confirmatory test B, validation dry run (draft addendum; the test tiles are not read): one job of each kind.
cd /root/autodl-tmp/supervisor_pilot || exit 1
PY=/root/autodl-tmp/landslide_project/.venv/torch-gpu/bin/python
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p formal/cb/dry/logs
$PY cb_prereg.py --draft > formal/cb/dry/logs/draft.log 2>&1 || { echo "DRAFT_FAILED $(date -u +%FT%TZ)" >> formal/cb/dry/logs/status.log; exit 1; }
SHA=$(sha256sum formal/CB_PREREG_DRAFT.json | cut -d" " -f1)
for J in near_DL_D_s17_d0 far_SF_D_s17_d0 Anear_SF_s17_d0; do
  $PY cb_run.py --job $J --prereg formal/CB_PREREG_DRAFT.json --prereg-sha256 $SHA --dry-run > formal/cb/dry/logs/$J.log 2>&1 &
done
wait
echo "DRY_DONE $(date -u +%FT%TZ) runs $(ls formal/cb/dry/runs 2>/dev/null | wc -l)" >> formal/cb/dry/logs/status.log
