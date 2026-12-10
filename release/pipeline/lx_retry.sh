#!/bin/bash
# Re-run training jobs that failed (CUDA OOM while another GPU script ran); the [ -f ckpt ] guard skips finished jobs.
cd /root/autodl-tmp/supervisor_pilot || exit 1
until grep -q ft_done lx/logs/train_status.log; do sleep 30; done
for f in lx/logs/SF_A_s2.log lx/logs/SF_A_s3.log; do [ -f "$f" ] && mv "$f" "$f.oom"; done
xargs -P 1 -I CMD bash -c CMD < lx/train_jobs.txt
echo "retry_done $(date) runs=$(ls lx/runs | wc -l)" >> lx/logs/train_status.log
