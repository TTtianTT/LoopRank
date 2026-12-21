#!/bin/bash
# Pilot v5 1B stage (Stage 27-30 step 2; PILOT_V5_PLAN.md §3-§5, §8, §11.1). Login node: Slurm management only.
# Two single-GPU chains; configs are generated and committed BEFORE this queue (scripts/v5_make_runs.py train1b).
# Usage: v5_1b_queue.sh "<chain A config names>" "<chain B config names>" <time A> <time B>
cd "$(dirname "$0")/../.."
R=configs/pilot_v5/runs/train1b
SUB="scripts/slurm/submit_v5.sh --wait-slot"
cfg() { for n in $1; do printf "%s " "$R/$n.json"; done; }
for n in $1 $2; do [ -f "$R/$n.json" ] || { echo "missing config $R/$n.json"; exit 1; }; done
$SUB --name 1b-A --time "$3" -- scripts/v5_train.py --skip-done --continue-on-error $(cfg "$1") || exit 1
$SUB --name 1b-B --time "$4" -- scripts/v5_train.py --skip-done --continue-on-error $(cfg "$2") || exit 1
echo QUEUE_DONE
