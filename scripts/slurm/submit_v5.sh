#!/bin/bash
# Pilot v5 submitter: scripts/slurm/submit.sh with --pilot v5 (prefix l5-, 25 GPU-h budget, B300q, own ledger).
exec "$(dirname "$0")/submit.sh" --pilot v5 "$@"
