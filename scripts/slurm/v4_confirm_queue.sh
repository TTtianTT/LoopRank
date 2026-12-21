#!/bin/bash
# Pilot v4 confirmation + Stage 25 (PLAN §9, §7). Run only after configs/pilot_v4/confirm.json is committed and pushed
# (commit f379a3c). Login node: Slurm management only; every job goes through the guarded submitter (2-GPU cap, budget).
#   1. confirm: re-hash every frozen file, then confirm4 + cross4 on the 12 x 3B finals (-> confirm) and 18 x 1B finals (-> confirm1b)
#   2. mech-A: interventions + representation + gradients on the 3B finals of A4 / B256 / S256, seeds 3-4 (confirm4; stats/donors from stat4)
#   3. mech-B: same for seed 5, then per-call gradients on the 1B-token intermediate checkpoints of all 9 runs (-> mech_1b)
# Every job re-hashes the freeze first (v4_freeze.py --verify) and v4_mechanism.py --freeze re-checks each checkpoint.
cd "$(dirname "$0")/../.."
set -e
FZ=configs/pilot_v4/confirm.json
CK=$(pwd)/cache/pilot_v4/ckpt/s24
N3=$(for s in 3 4 5; do printf "B256-s$s,A4-s$s,A3-FM-B256-s$s,S256-s$s,"; done); N3=${N3%,}
N1=$(for s in 0 1 2; do printf "S256-s$s,D256-s$s,B256-s$s,A4-s$s,A3-FM-s$s,A2-s$s,"; done); N1=${N1%,}
models() { local tag=$1; shift; local o=""; for s in "$@"; do for a in A4 B256 S256; do o+="$a-s$s=$CK/$a-s$s/$tag.pt,"; done; done; echo "${o%,}"; }
MECH="--set confirm4 --stat stat4 --freeze $FZ"

scripts/slurm/submit_v4.sh --wait-slot --name confirm-eval --time 00:30:00 -- scripts/v3_chain.py \
  "scripts/v4_freeze.py --verify" \
  "scripts/v4_eval.py --freeze $FZ --names $N3 --sets confirm4,cross4 --out confirm" \
  "scripts/v4_eval.py --freeze $FZ --names $N1 --sets confirm4,cross4 --out confirm1b"
scripts/slurm/submit_v4.sh --wait-slot --name mech-A --time 00:50:00 -- scripts/v3_chain.py \
  "scripts/v4_freeze.py --verify" \
  "scripts/v4_mechanism.py all --models $(models final 3 4) $MECH --out mech"
scripts/slurm/submit_v4.sh --wait-slot --name mech-B --time 00:50:00 -- scripts/v3_chain.py \
  "scripts/v4_freeze.py --verify" \
  "scripts/v4_mechanism.py all --models $(models final 5) $MECH --out mech" \
  "scripts/v4_mechanism.py grads --models $(models model_tok1000M 3 4 5) $MECH --out mech_1b"
echo QUEUE_DONE
