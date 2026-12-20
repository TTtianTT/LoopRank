#!/bin/bash
# Stage 23 evaluation + Stage 24 submission queue (login node; Slurm management only). Every job goes through the
# guarded submitter (account-wide 2-GPU cap incl. pending jobs, 25 GPU-h budget; both re-checked under its lock);
# --wait-slot blocks until a slot is free. One job per 3B run (time limit 1:35:00, measured need ~1.2 h), in the
# pre-registered priority order (PILOT_V4_PLAN.md §6.4 / R3).
# Usage: v4_s24_queue.sh <data-prep job id>
cd "$(dirname "$0")/../.."
PREP=$1
R=configs/pilot_v4/runs/s24
SUB="scripts/slurm/submit_v4.sh --wait-slot"
SEL=results/pilot_v4/analysis/s23_selection.json
MAN=manifests/pilot_v4/data_manifest.json
T=01:35:00
done_run() { [ -f results/pilot_v4/s23/$1/summary.json ] && grep -q '"status": "COMPLETED"' results/pilot_v4/s23/$1/summary.json; }
run() { $SUB --name "s24-$1" --time $T -- scripts/v4_train.py --skip-done $R/$1.json || exit 1; }
# secondary-candidate runs only while consumed + reserved + this run (1.58 h limit) + the protected later stages
# (Stage 25 0.6 + Stage 26 0.5 + confirmation 0.3 + margin 1.0 = 2.4 GPU-h) stay within the 25 GPU-h budget
room() {
  while scripts/slurm/submit_v4.sh --status | grep -q "user_gpus_all_projects=2"; do sleep 60; done
  scripts/slurm/submit_v4.sh --status | python3 -c "
import re,sys; s=sys.stdin.read(); c=float(re.search(r'consumed=([0-9.]+)',s).group(1)); r=float(re.search(r'reserved=([0-9.]+)',s).group(1))
print(f'[room] consumed={c} reserved={r} projected_with_run={c+r+1.5833+2.4:.2f}'); sys.exit(0 if c+r+1.5833+2.4<=25 else 1)"; }
# 0. data: the prep job must have finished and train4 must hold a single epoch for the longest run (58,172 steps)
while squeue -h -j "$PREP" 2>/dev/null | grep -q .; do sleep 60; done
python3 - <<PY || { echo "train4 check FAILED"; exit 1; }
import json; m = json.load(open("$MAN"))["sets"]["train4"]
print("train4 tokens", m["n_tokens"], "steps/epoch", m["steps_per_epoch_65536"]); assert m["steps_per_epoch_65536"] >= 58172
PY
# 1. Stage 23 dev4 / confirm3 / cross3 evaluation of the S256 / D256 runs that exist, then the CPU analysis
until done_run S256-s2; do sleep 60; done
N=$(for n in S256-s0 S256-s1 S256-s2 D256-s0 D256-s1 D256-s2; do done_run $n && printf "%s," $n; done | sed 's/,$//')
$SUB --name s23-evalA --time 00:20:00 -- scripts/v4_eval.py --src v4:s23 --names $N --sets dev4,confirm3,cross3 --out s23_eval || exit 1
EA=$(awk -F'\t' '$3=="l4-s23-evalA"{j=$2} END{print j}' results/pilot_v4/submissions.tsv)
scripts/slurm/submit_v4.sh --cpu --dep "$EA" --name an-s23 --time 00:20:00 -- scripts/v4_analyze_s23.py || exit 1
# 2. A4 seed 3 does not depend on the selection
run A4-s3
until [ -f $SEL ] && grep -q '"primary"' $SEL; do sleep 60; done
P=$(python3 -c "import json;print(json.load(open('$SEL'))['primary'])")
S=$(python3 -c "import json;print(json.load(open('$SEL'))['secondary'])")
FM=$([ "$P" = "S256" ] && echo A3-FM || echo A3-FM-B256)
echo "primary=$P secondary=$S fm=$FM"
run $P-s3; run $FM-s3
# Stage 23 remainder (D256-s2 if missed above, S128, S384): one short evaluation once lane B is done
until done_run S384-s0 || ! squeue -h -u $USER -n l4-s23-LB | grep -q .; do sleep 60; done
N2=$(for n in D256-s2 S128-s0 S384-s0; do done_run $n && printf "%s," $n; done | sed 's/,$//')
[ -n "$N2" ] && { $SUB --name s23-evalB --time 00:15:00 -- scripts/v4_eval.py --src v4:s23 --names $N2 --sets dev4,confirm3,cross3 --out s23_eval || exit 1; }
for s in 4 5; do run A4-s$s; run $P-s$s; run $FM-s$s; done
for s in 3 4 5; do if room; then run $S-s$s; else echo "SKIP $S-s$s (budget room)"; fi; done
echo QUEUE_DONE
