#!/bin/bash
# Pilot v3 submitter: scripts/slurm/submit.sh with --pilot v3 (prefix l3-, 20 GPU-h budget, B300q, own ledger).
exec "$(dirname "$0")/submit.sh" --pilot v3 "$@"
