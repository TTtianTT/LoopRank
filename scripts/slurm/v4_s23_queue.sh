#!/bin/bash
# Stage 22 dev4 evaluation + Stage 23 submission queue (login node; Slurm management only). Every job goes through the
# guarded submitter (account-wide 2-GPU cap incl. pending jobs, 25 GPU-h budget, both re-checked under the lock);
# --wait-slot blocks until a slot is free. Usage: v4_s23_queue.sh <data-prep job id>
cd "$(dirname "$0")/../.."
PREP=$1
R=configs/pilot_v4/runs/s23
SUB="scripts/slurm/submit_v4.sh --wait-slot"
SCREEN_NEW="S16-s0,S32-s0,S64-s0,S128-s0,S192-s0,S256-s0,S320-s0,S384-s0,S448-s0,D256-s0,D2c-64-s0,D2c-256-s0,D1-256-s0,D2-256-s0,S256-first-s0,S256-interleave-s0,Bu256-s0,B256-s0"
SCREEN_V3="A2-s0,A3-s0,A4-s0,B16-s0,B32-s0,B64-s0,B128-s0,B256-s0,D64-s0,D1-64-s0,D2-64-s0,C64-s0,C64const-s0,C64scale-s0,C32-s0,C128-s0"
S18_V3=$(for n in A4 A3 A3-FM A2 B256 B64 B16 D64 C64; do for s in 0 1 2; do printf "%s-s%s," $n $s; done; done | sed 's/,$//')
# lane A: Stage 23 seeds 0/1 of S256 and D256 (needs no new data: dev3 is evaluated during training)
$SUB --name s23-LA --time 02:15:00 -- scripts/v4_train.py --skip-done --continue-on-error \
    $R/S256-s0.json $R/D256-s0.json $R/S256-s1.json $R/D256-s1.json || exit 1
# lane B (after the data job): dev4 evaluation of every screening checkpoint and of the reused v3 Stage 18 checkpoints,
# then the remaining Stage 23 runs
$SUB --dep "$PREP" --name s23-LB --time 02:30:00 -- scripts/v3_chain.py --keep-going \
    "scripts/v4_eval.py --src v4:screen --names $SCREEN_NEW --sets dev4 --out screen_dev4" \
    "scripts/v4_eval.py --src v3:screen --names $SCREEN_V3 --sets dev4 --out screen_dev4_v3" \
    "scripts/v4_eval.py --src v3:s18 --names $S18_V3 --sets dev4 --out s23_eval_v3" \
    "scripts/v4_train.py --skip-done --continue-on-error $R/S256-s2.json $R/D256-s2.json $R/S128-s0.json $R/S384-s0.json" || exit 1
echo QUEUE_DONE
