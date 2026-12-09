#!/bin/bash
# Longxi replication training queue (validation only; the test rows are never read here).
cd /root/autodl-tmp/supervisor_pilot || exit 1
PY=/root/autodl-tmp/landslide_project/.venv/torch-gpu/bin/python
export PYTHONWARNINGS=ignore
mkdir -p lx/runs lx/logs lx/ckpt
J=lx/train_jobs.txt; : > $J
for a in deeplab:DL segformer:SF; do arch=${a%%:*}; tag=${a##*:}; for u in A B C D; do for s in 17 42 123 1 2 3 4 5 6 7; do
  echo "[ -f lx/ckpt/$tag/$u/seed$s.pt ] || $PY lx_train.py --arch $arch --unit $u --seed $s --out lx/runs/${tag}_${u}_s$s.json --save lx/ckpt/$tag/$u/seed$s.pt > lx/logs/${tag}_${u}_s$s.log 2>&1" >> $J
done; done; done
echo "jobs: $(wc -l < $J) started $(date)" > lx/logs/train_status.log
xargs -P 4 -I CMD bash -c CMD < $J
echo "ft_done $(date)" >> lx/logs/train_status.log
$PY lx_dino.py --outdir lx/dino > lx/logs/dino_sat.log 2>&1
echo "LX_TRAIN_DONE $(date)" >> lx/logs/train_status.log
