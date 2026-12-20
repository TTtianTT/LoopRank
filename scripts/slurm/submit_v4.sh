#!/bin/bash
# Pilot v4 submitter: scripts/slurm/submit.sh with --pilot v4 (prefix l4-, 25 GPU-h budget, B300q, own ledger).
exec "$(dirname "$0")/submit.sh" --pilot v4 "$@"
