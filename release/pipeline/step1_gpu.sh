#!/bin/bash
# Step-1 validation-only GPU checks (no test tile is read): source held-out inference, training length, data volume.
cd /root/autodl-tmp/supervisor_pilot || exit 1
PY=/root/autodl-tmp/landslide_project/.venv/torch-gpu/bin/python
export PYTHONWARNINGS=ignore
mkdir -p lx/check lx/logs/check
$PY make_all_manifests.py > lx/logs/check/manifests.log 2>&1 || { echo "MANIFESTS_FAILED" >> lx/logs/check/status.log; exit 1; }
J=lx/check_jobs.txt; : > $J
for s in 17 42 123; do
  for u in B D; do for n in 1600 3200; do
    echo "[ -f lx/check/DL_${u}_${n}poly_s$s.json ] || $PY lx_train2.py --arch deeplab --unit $u --steps $n --sched poly --seed $s --out lx/check/DL_${u}_${n}poly_s$s.json > lx/logs/check/DL_${u}_${n}_s$s.log 2>&1" >> $J
  done; done
  for c in C D; do
    echo "[ -f lx/check/DL_Longxi_${c}all_3200poly_s$s.json ] || $PY lx_train2.py --arch deeplab --manifest lx/manifests_all/Longxi_${c}_all.csv --steps 3200 --sched poly --seed $s --out lx/check/DL_Longxi_${c}all_3200poly_s$s.json > lx/logs/check/DL_Longxi_${c}all_s$s.log 2>&1" >> $J
    echo "[ -f lx/check/DL_Moxitaidi_${c}all_3200poly_s$s.json ] || $PY pilot.py --unit $c --manifest lx/manifests_all/Moxitaidi_${c}_all.csv --steps 3200 --sched poly --seed $s --out lx/check/DL_Moxitaidi_${c}all_3200poly_s$s.json > lx/logs/check/DL_Moxitaidi_${c}all_s$s.log 2>&1" >> $J
  done
done
echo "jobs $(wc -l < $J) start $(date)" >> lx/logs/check/status.log
$PY lx_src_heldout.py > lx/logs/check/src_heldout.log 2>&1 && echo "src_heldout_done $(date)" >> lx/logs/check/status.log
xargs -P 3 -I CMD bash -c CMD < $J
echo "STEP1_GPU_DONE $(date)" >> lx/logs/check/status.log
