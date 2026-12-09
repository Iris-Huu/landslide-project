#!/bin/bash
# Step-1b validation-only check (no test tile is read): SegFormer training length for the collapsed Longxi cells B and D.
# Rules were written before launch in step1b_rules.md (its SHA-256 is logged below).
cd /root/autodl-tmp/supervisor_pilot || exit 1
PY=/root/autodl-tmp/landslide_project/.venv/torch-gpu/bin/python
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
mkdir -p lx/check lx/logs/check
echo "STEP1B_SF start $(date -u +%FT%TZ) rules_sha256 $(sha256sum step1b_rules.md | cut -d' ' -f1)" >> lx/logs/check/status.log
J=lx/check_jobs_sf.txt; : > $J
for s in 17 42 123; do for u in B D; do for n in 800 1600; do
  echo "[ -f lx/check/SF_${u}_${n}poly_s$s.json ] || $PY lx_train2.py --arch segformer --unit $u --steps $n --sched poly --seed $s --out lx/check/SF_${u}_${n}poly_s$s.json > lx/logs/check/SF_${u}_${n}_s$s.log 2>&1" >> $J
done; done; done
xargs -P 3 -I CMD bash -c CMD < $J
echo "STEP1B_SF_DONE $(date -u +%FT%TZ) results $(ls lx/check/SF_*poly_s*.json 2>/dev/null | wc -l)" >> lx/logs/check/status.log
