#!/bin/bash
#SBATCH --partition=B300q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=logs/slurm-%x-%j.out
# Single-GPU job. Never submit directly: use scripts/slurm/submit.sh (enforces the global 2-GPU cap + budget).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source scripts/env.sh
echo "JOB ${SLURM_JOB_ID} ${SLURM_JOB_NAME} on $(hostname) start $(date -Is)"
echo "GIT $(git rev-parse HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "CMD: $*"
srun .venv/bin/python "$@"
echo "END $(date -Is)"
