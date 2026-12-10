#!/bin/bash
# Step 2b validation dry run (draft addendum; the test band is not read): one DeepLab and one SegFormer A job at k = 4.
cd /root/autodl-tmp/supervisor_pilot || exit 1
PY=/root/autodl-tmp/landslide_project/.venv/torch-gpu/bin/python
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
mkdir -p lx/fta/dry/logs
$PY fta_prereg.py --draft > lx/fta/dry/logs/draft.log 2>&1 || { echo "DRAFT_FAILED" >> lx/fta/dry/logs/status.log; exit 1; }
SHA=$(sha256sum lx/FTA_PREREG_DRAFT.json | cut -d" " -f1)
for J in ftA_DL_s17_k4d0 ftA_SF_s17_k4d0; do
  $PY fta_run.py --job $J --prereg lx/FTA_PREREG_DRAFT.json --prereg-sha256 $SHA --dry-run > lx/fta/dry/logs/$J.log 2>&1 &
done
wait
echo "DRY_DONE $(date -u +%FT%TZ) runs $(ls lx/fta/dry/runs 2>/dev/null | wc -l)" >> lx/fta/dry/logs/status.log
