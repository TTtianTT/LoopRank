#!/bin/bash
#SBATCH --partition=B300q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=logs/slurm-%x-%j.out
# CPU-only job (no GPU requested). Usage via scripts/slurm/submit.sh --cpu ...
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source scripts/env.sh
export CUDA_VISIBLE_DEVICES=""
echo "JOB ${SLURM_JOB_ID} ${SLURM_JOB_NAME} on $(hostname) start $(date -Is) (CPU only)"
echo "GIT $(git rev-parse HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l)"
echo "CMD: $*"
srun .venv/bin/python "$@"
echo "END $(date -Is)"
