#!/bin/bash
# Block until the given Slurm job ids leave the queue, then print their sacct state.
# Usage: scripts/slurm/wait_jobs.sh JOBID [JOBID ...]
set -uo pipefail
while true; do
  live=0
  for j in "$@"; do
    if squeue -h -j "$j" 2>/dev/null | grep -q .; then live=1; fi
  done
  (( live == 0 )) && break
  sleep 20
done
sleep 5
sacct -X -n -P -j "$(IFS=,; echo "$*")" --format=JobID,JobName,State,Elapsed,ExitCode
