#!/bin/bash
# Resume of v4_s24_queue.sh after its stall (2026-12-20 14:42 → 2026-12-21 02:30, RUN_LOG "queue stall").
# Cause: the original queue built the s23-evalA name list *before* --wait-slot blocked for a GPU slot, so evalA covered
# only the runs finished at that moment (S256-s0, S256-s2, D256-s0); with < 3 S256 seeds on dev4 the analysis
# (correctly) wrote no "primary", and the queue waited forever. No GPU time was spent while it waited.
# This script: (1) evaluates every finished Stage 23 run on dev4/confirm3/cross3 (v4_eval skips the ones already done),
# (2) re-runs the CPU analysis, (3) submits the remaining Stage 24 runs in the original pre-registered order
# (A4-s3 is already COMPLETED and is not resubmitted). Same guarded submitter, same time limits, same room() rule.
# Login node; Slurm management only.
cd "$(dirname "$0")/../.."
R=configs/pilot_v4/runs/s24
SUB="scripts/slurm/submit_v4.sh --wait-slot"
SEL=results/pilot_v4/analysis/s23_selection.json
T=01:35:00
done_s23() { [ -f results/pilot_v4/s23/$1/summary.json ] && grep -q '"status": "COMPLETED"' results/pilot_v4/s23/$1/summary.json; }
run() { $SUB --name "s24-$1" --time $T -- scripts/v4_train.py --skip-done $R/$1.json || exit 1; }
room() {
  while scripts/slurm/submit_v4.sh --status | grep -q "user_gpus_all_projects=2"; do sleep 60; done
  scripts/slurm/submit_v4.sh --status | python3 -c "
import re,sys; s=sys.stdin.read(); c=float(re.search(r'consumed=([0-9.]+)',s).group(1)); r=float(re.search(r'reserved=([0-9.]+)',s).group(1))
print(f'[room] consumed={c} reserved={r} projected_with_run={c+r+1.5833+2.4:.2f}'); sys.exit(0 if c+r+1.5833+2.4<=25 else 1)"; }
echo "RESUME $(date -Iseconds)"
ALL="S256-s0 S256-s1 S256-s2 D256-s0 D256-s1 D256-s2 S128-s0 S384-s0"
for n in $ALL; do done_s23 $n || { echo "missing s23 run $n"; exit 1; }; done
N=$(echo $ALL | tr ' ' ',')
$SUB --name s23-evalA2 --time 00:20:00 -- scripts/v4_eval.py --src v4:s23 --names $N --sets dev4,confirm3,cross3 --out s23_eval || exit 1
EA=$(awk -F'\t' '$3=="l4-s23-evalA2"{j=$2} END{print j}' results/pilot_v4/submissions.tsv)
scripts/slurm/submit_v4.sh --cpu --dep "$EA" --name an-s23b --time 00:20:00 -- scripts/v4_analyze_s23.py || exit 1
AN=$(awk -F'\t' '$3=="l4-an-s23b"{j=$2} END{print j}' results/pilot_v4/submissions.tsv)
# wait for the analysis job to leave the queue, then require a selection (fail loudly instead of waiting forever)
while squeue -h -j "$AN" 2>/dev/null | grep -q .; do sleep 30; done
grep -q '"primary"' $SEL || { echo "SELECTION MISSING after an-s23b ($AN) — stop"; exit 1; }
P=$(python3 -c "import json;print(json.load(open('$SEL'))['primary'])")
S=$(python3 -c "import json;print(json.load(open('$SEL'))['secondary'])")
FM=$([ "$P" = "S256" ] && echo A3-FM || echo A3-FM-B256)
echo "primary=$P secondary=$S fm=$FM"
run $P-s3; run $FM-s3
for s in 4 5; do run A4-s$s; run $P-s$s; run $FM-s$s; done
for s in 3 4 5; do if room; then run $S-s$s; else echo "SKIP $S-s$s (budget room)"; fi; done
echo QUEUE_DONE
