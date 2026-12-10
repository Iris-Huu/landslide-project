#!/bin/bash
# Confirmatory test A, validation dry run (draft addendum; the test band is not read): one job of each kind.
cd /root/autodl-tmp/supervisor_pilot || exit 1
PY=/root/autodl-tmp/landslide_project/.venv/torch-gpu/bin/python
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p lx/ca/dry/logs
$PY ca_prereg.py --draft > lx/ca/dry/logs/draft.log 2>&1 || { echo "DRAFT_FAILED $(date -u +%FT%TZ)" >> lx/ca/dry/logs/status.log; exit 1; }
SHA=$(sha256sum lx/CA_PREREG_DRAFT.json | cut -d" " -f1)
for J in far_DL_B_s17_far_d0 Afar_SF_s17_far_d0 tentq_SF_D_s17; do
  $PY ca_run.py --job $J --prereg lx/CA_PREREG_DRAFT.json --prereg-sha256 $SHA --dry-run > lx/ca/dry/logs/$J.log 2>&1 &
done
wait
echo "DRY_DONE $(date -u +%FT%TZ) runs $(ls lx/ca/dry/runs 2>/dev/null | wc -l)" >> lx/ca/dry/logs/status.log
