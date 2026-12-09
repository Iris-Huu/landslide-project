#!/bin/bash
# Start test B only after test A's queue and statistics have finished (keeps the load at 6 jobs; not part of either addendum).
cd /root/autodl-tmp/supervisor_pilot || exit 1
until grep -qE 'CA_DONE|CA_STATS_FAILED' lx/ca/status.log 2>/dev/null; do sleep 30; done
bash cb_queue.sh
