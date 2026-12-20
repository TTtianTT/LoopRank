#!/bin/bash
# Extra Stage 23 seeds (PLAN R5): S128 and S384, seeds 1 and 2, 1B tokens, v3 protocol — submitted only after the Stage 24
# queue has submitted everything, and only while the budget room rule holds (same rule as the Stage 24 secondary runs).
# Login node; Slurm management only; every job via the guarded submitter.
cd "$(dirname "$0")/../.."
R=configs/pilot_v4/runs/s23
until grep -q "QUEUE_DONE" logs/v4_s24_queue.log; do sleep 120; done
room() {
  while scripts/slurm/submit_v4.sh --status | grep -q "user_gpus_all_projects=2"; do sleep 60; done
  scripts/slurm/submit_v4.sh --status | python3 -c "
import re,sys; s=sys.stdin.read(); c=float(re.search(r'consumed=([0-9.]+)',s).group(1)); r=float(re.search(r'reserved=([0-9.]+)',s).group(1))
print(f'[room] consumed={c} reserved={r} projected_with_run={c+r+0.6+2.4:.2f}'); sys.exit(0 if c+r+0.6+2.4<=25 else 1)"; }
for n in S128-s1 S384-s1 S128-s2 S384-s2; do
  if room; then scripts/slurm/submit_v4.sh --wait-slot --name s23x-$n --time 00:36:00 -- scripts/v4_train.py --skip-done $R/$n.json || exit 1
  else echo "SKIP $n (budget room)"; fi
done
echo QUEUE_DONE
