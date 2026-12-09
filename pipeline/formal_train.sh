#!/bin/bash
# Formal training queue (validation only; no test tile is read here).
cd /root/autodl-tmp/supervisor_pilot || exit 1
PY=/root/autodl-tmp/landslide_project/.venv/torch-gpu/bin/python
export PYTHONWARNINGS=ignore
mkdir -p formal/runs formal/logs formal/ckpt
$PY make_random_split.py > formal/logs/make_random_split.log 2>&1 || { echo SPLIT_FAILED > formal/logs/train_status.log; exit 1; }
J=formal/train_jobs.txt; : > $J
for u in A B C D; do for s in 17 42 123 1 2 3 4 5 6 7; do
  echo "[ -f formal/ckpt/E2_DL/$u/seed$s.pt ] || $PY pilot.py --unit $u --steps 400 --sched const --seed $s --out formal/runs/E2_DL_${u}_s$s.json --save formal/ckpt/E2_DL/$u/seed$s.pt > formal/logs/E2_DL_${u}_s$s.log 2>&1" >> $J
done; done
for pair in Mengdong:D Hokkaido:D Palu:D Lombok:D Longxi_SAT:D Jiuzhai_UAV_0.5m:C Longxi_UAV:C; do src=${pair%%:*}; u=${pair##*:}; for s in 17 42 123; do
  echo "[ -f formal/ckpt/X9/$src/seed$s.pt ] || $PY pilot.py --unit $u --manifest manifests/$src.csv --steps 400 --sched const --seed $s --out formal/runs/X9_${src}_s$s.json --save formal/ckpt/X9/$src/seed$s.pt > formal/logs/X9_${src}_s$s.log 2>&1" >> $J
done; done
for g in 3 5; do for s in 17 42 123; do
  echo "[ -f formal/ckpt/X5/C_deg${g}m/seed$s.pt ] || $PY pilot.py --unit C --steps 400 --sched const --seed $s --degrade-gsd $g --out formal/runs/X5_C_deg${g}m_s$s.json --save formal/ckpt/X5/C_deg${g}m/seed$s.pt > formal/logs/X5_C_deg${g}m_s$s.log 2>&1" >> $J
done; done
for s in 17 42 123; do
  echo "[ -f formal/ckpt/X5b/D_blur/seed$s.pt ] || $PY pilot_blur.py --seed $s --out formal/runs/X5b_D_blur_s$s.json --save formal/ckpt/X5b/D_blur/seed$s.pt > formal/logs/X5b_D_blur_s$s.log 2>&1" >> $J
  echo "[ -f formal/ckpt/X1/random/seed$s.pt ] || $PY pilot.py --unit A --manifest manifests/random_train237.csv --steps 400 --sched const --seed $s --out formal/runs/X1_random_s$s.json --save formal/ckpt/X1/random/seed$s.pt > formal/logs/X1_random_s$s.log 2>&1" >> $J
done
echo "jobs: $(wc -l < $J)" > formal/logs/train_status.log
xargs -P 4 -I CMD bash -c CMD < $J
echo "deeplab_done $(date)" >> formal/logs/train_status.log
$PY dino_formal.py --variant sat493m --outdir formal/dino > formal/logs/dino_sat.log 2>&1 &
$PY dino_formal.py --variant lvd1689m --outdir formal/dino > formal/logs/dino_lvd.log 2>&1 &
wait
echo "FORMAL_TRAIN_DONE $(date)" >> formal/logs/train_status.log
