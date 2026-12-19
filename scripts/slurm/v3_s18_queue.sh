#!/bin/bash
# Stage 18 / Stage 17-confirm submission queue (login node; Slurm management only — every job goes through the guarded
# submitter, which re-checks the account-wide 2-GPU cap and the 20 GPU-h budget under its lock; --wait-slot blocks
# until a slot is free). Order: seed rounds (lane 1 / lane 2), LR-robustness job, Stage 17 per A4 seed.
cd "$(dirname "$0")/../.."
R=configs/pilot_v3/runs/s18
SUB="scripts/slurm/submit_v3.sh --wait-slot"
wait_done() {  # wait until results/pilot_v3/s18/$1/summary.json reports COMPLETED
  until [ -f results/pilot_v3/s18/$1/summary.json ] && grep -q '"status": "COMPLETED"' results/pilot_v3/s18/$1/summary.json; do sleep 60; done
}
for s in 0 1 2; do
  $SUB --name s18-L1-s$s --time 02:00:00 -- scripts/v3_train.py --skip-done --continue-on-error \
      $R/A4-s$s.json $R/B64-s$s.json $R/C64-s$s.json $R/D64-s$s.json || exit 1
  $SUB --name s18-L2-s$s --time 02:15:00 -- scripts/v3_train.py --skip-done --continue-on-error \
      $R/A3-FM-s$s.json $R/A3-s$s.json $R/A2-s$s.json $R/B16-s$s.json $R/B256-s$s.json || exit 1
  if [ $s -ge 1 ]; then
    p=$((s-1)); wait_done A4-s$p
    $SUB --name s17-s18-s$p --time 00:40:00 -- scripts/v3_stage17.py --stage s18 --a4 A4-s$p --r 64 --p2-lr 3e-3 || exit 1
  fi
done
$SUB --name s18-lr --time 01:00:00 -- scripts/v3_train.py --skip-done --continue-on-error $R/A4lr6e-4-s0.json $R/B64lr6e-4-s0.json || exit 1
wait_done A4-s2
$SUB --name s17-s18-s2 --time 00:40:00 -- scripts/v3_stage17.py --stage s18 --a4 A4-s2 --r 64 --p2-lr 3e-3 || exit 1
echo QUEUE_DONE
