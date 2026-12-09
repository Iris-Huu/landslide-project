#!/bin/bash
# Operational restart of the frozen step-2 queue (ft_queue.sh itself unchanged). Waits until the jobs that were running
# have finished, writes a note, then relaunches the queue with CPU thread limits: the container has a 25-core quota and
# every process had started 208 threads, leaving the GPU mostly idle. The queue skips every job that already has a
# result or an opened marker, so no job runs twice and no job was interrupted.
cd /root/autodl-tmp/supervisor_pilot || exit 1
while ps -eo args | grep -q "[f]t_run.py"; do sleep 15; done
{
  echo "restart $(date -u +%FT%TZ)"
  echo "  queue stopped at about 15:41Z: bash ft_queue.sh and its xargs were killed; the 3 running jobs"
  echo "  (ft_DL_B_s17_k4d0, k4d1, k4d2) were left to finish."
  echo "  reason: CPU oversubscription (25-core quota, 208 threads per process, GPU mostly idle)."
  echo "  relaunched with OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=6; addendum, scripts and jobs unchanged."
  echo "  results so far: $(ls lx/ft/runs | wc -l); opened markers: $(ls lx/ft/opened | wc -l)"
} >> lx/ft/RESTART_NOTE.txt
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
setsid nohup bash ft_queue.sh >> lx/ft/queue.out 2>&1 < /dev/null &
