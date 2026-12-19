#!/bin/bash
# Pilot v2 submitter: scripts/slurm/submit.sh with --pilot v2 (prefix l2-, 8 GPU-h budget, B200q, own ledger).
exec "$(dirname "$0")/submit.sh" --pilot v2 "$@"
