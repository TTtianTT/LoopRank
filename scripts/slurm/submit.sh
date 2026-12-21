#!/bin/bash
# Guarded Slurm submitter for LoopRank (the ONLY way this project submits jobs).
#
#   scripts/slurm/submit.sh [--pilot v1|v2] [--partition P] [--cpu] [--wait-slot] [--dep JOBID] [--mem 96G] --name NAME --time HH:MM:SS -- script.py [args]
#
# --pilot v1 (default, unchanged): job prefix lr-, budget 10 GPU-h, ledger results/pilot_v1/submissions.tsv, partition B300q.
# --pilot v2: job prefix l2-, budget 8 GPU-h (Pilot v2 only), ledger results/pilot_v2/submissions.tsv, partition B200q
#   (B300q was fully drained when Pilot v2 started; see PILOT_V2_PLAN.md §3).
# --pilot v3: job prefix l3-, budget 20 GPU-h (Pilot v3 only), ledger results/pilot_v3/submissions.tsv, partition B300q.
#   v3 change (PILOT_V3_PLAN.md §2): --wait-slot no longer holds the submit lock while it waits; every retry
#   re-acquires the lock and re-checks budget + cap from scratch, so a waiting GPU submission cannot block others.
# --pilot v4: job prefix l4-, budget 25 GPU-h (Pilot v4 only, PILOT_V4_PLAN.md §0), ledger results/pilot_v4/submissions.tsv,
#   partition B300q. Same guards; the cap still counts every job of the account (all projects, running + pending).
# --pilot v5: job prefix l5-, budget 25 GPU-h (Pilot v5 only, PILOT_V5_PLAN.md §0; counted from 2026-12-21 12:00, the
#   start of v5, and only over l5-* jobs), ledger results/pilot_v5/submissions.tsv, partition B300q. Same guards.
#
# Guards (checked under a single flock so two submitters can never race):
#   1. Global GPU cap: sum of GPUs over ALL of this user's jobs in squeue (running + pending + array tasks,
#      every project, interactive allocations included) + requested GPUs must be <= GPU_CAP (2).
#      Pending jobs count, because they may start at any time.
#   2. Pilot GPU budget: consumed GPU-h of all <prefix>* jobs of that pilot (sacct, every state incl. failed/cancelled)
#      + conservative remaining of running/pending lr-* jobs (GPUs x (time limit - elapsed))
#      + GPUs x time limit of the new job must be <= BUDGET_GPU_H (10).
#   --wait-slot: wait (poll 60 s) while the GPU cap is reached. The budget guard never waits; it refuses.
# Every submission is appended to results/pilot_v1/submissions.tsv (job id, command, git commit, config hash).
set -euo pipefail
cd "$(dirname "$0")/../.."
GPU_CAP=2
LOCK=/tmp/looprank-submit-$USER.lock
PILOT=v1; PART=""

CPU=0; WAIT=0; DEP=""; NAME=""; TIME=""; MEM=""; STATUS=0; EXCL=""; NODES=""; CPUS=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --pilot) PILOT="$2"; shift 2 ;;
    --partition) PART="$2"; shift 2 ;;
    --status) STATUS=1; shift ;;
    --cpu) CPU=1; shift ;;
    --wait-slot) WAIT=1; shift ;;
    --dep) DEP="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --time) TIME="$2"; shift 2 ;;
    --mem) MEM="$2"; shift 2 ;;
    --cpus) CPUS="$2"; shift 2 ;;
    --exclude) EXCL="$2"; shift 2 ;;
    --nodelist) NODES="$2"; shift 2 ;;
    --) shift; break ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done
case "$PILOT" in
  v1) PREFIX=lr-; BUDGET_GPU_H=10.0; SINCE=2026-12-19T00:00; LEDGER=results/pilot_v1/submissions.tsv; DEF_PART=B300q ;;
  v2) PREFIX=l2-; BUDGET_GPU_H=8.0;  SINCE=2026-12-19T00:00; LEDGER=results/pilot_v2/submissions.tsv; DEF_PART=B200q ;;
  v3) PREFIX=l3-; BUDGET_GPU_H=20.0; SINCE=2026-12-19T00:00; LEDGER=results/pilot_v3/submissions.tsv; DEF_PART=B300q ;;
  v4) PREFIX=l4-; BUDGET_GPU_H=25.0; SINCE=2026-12-20T00:00; LEDGER=results/pilot_v4/submissions.tsv; DEF_PART=B300q ;;
  v5) PREFIX=l5-; BUDGET_GPU_H=25.0; SINCE=2026-12-21T12:00; LEDGER=results/pilot_v5/submissions.tsv; DEF_PART=B300q ;;
  *) echo "unknown pilot $PILOT" >&2; exit 2 ;;
esac
[[ -n "$PART" ]] || PART=$DEF_PART
if (( STATUS == 1 )); then :; else
[[ -n "$NAME" && -n "$TIME" && $# -ge 1 ]] || { echo "usage: submit.sh [--cpu] --name N --time HH:MM:SS -- script.py args" >&2; exit 2; }
fi
NEED_GPU=$(( CPU == 1 ? 0 : 1 ))

tsec() { awk -F: '{ if (NF==3) print $1*3600+$2*60+$3; else if (NF==2) print $1*60+$2; else print $1*60 }' <<<"$1"; }

user_gpus() {   # GPUs held or requested by every live job of this user (all projects)
  local total=0 j line st g ids
  ids=$(squeue -u "$USER" -r -h -o %i) || { echo "ERR"; return 0; }
  for j in $ids; do
    line=$(scontrol show job -o "$j" 2>/dev/null || true)
    st=$(grep -oE 'JobState=[A-Z_]+' <<<"$line" | cut -d= -f2 || true)
    case "$st" in COMPLETED|FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|PREEMPTED|BOOT_FAIL|DEADLINE|"") continue ;; esac
    g=$(grep -oE '(AllocTRES|ReqTRES)=[^ ]*' <<<"$line" | grep -oE 'gres/gpu=[0-9]+' | cut -d= -f2 | sort -n | tail -1 || true)
    if [[ -z "$g" ]]; then   # fall back to TresPerNode x nodes
      g=$(grep -oE 'TresPerNode=[^ ]*gpu[^ ]*' <<<"$line" | grep -oE '[0-9]+$' || echo 0)
      [[ -z "$g" ]] && g=0
    fi
    total=$(( total + g ))
  done
  echo "$total"
}

budget_state() {   # prints: consumed_gpu_h remaining_reserved_gpu_h
  sacct -u "$USER" -S "$SINCE" -X -n -P --format=JobName,State,ElapsedRaw,TimelimitRaw,AllocTRES,ReqTRES 2>/dev/null | awk -F'|' -v pre="$PREFIX" '
    index($1, pre) == 1 {
      g = 0
      n = split($5 "," $6, kv, ",")
      for (i = 1; i <= n; i++) if (kv[i] ~ /^gres\/gpu=/) { split(kv[i], a, "="); if (a[2] + 0 > g) g = a[2] + 0 }
      used += g * $3 / 3600
      if ($2 == "RUNNING" || $2 == "REQUEUED" || $2 == "SUSPENDED") {
        rem = $4 * 60 - $3; if (rem < 0) rem = 0; res += g * rem / 3600 }
    }
    END { printf "%.4f %.4f\n", used + 0, res + 0 }' | {
    # pending jobs (incl. those held by a dependency, which sacct does not list) are reserved from squeue: full time limit
    read -r used res
    pend=$(squeue -u "$USER" -h -t PENDING -o "%j|%l|%b" 2>/dev/null | awk -F'|' -v pre="$PREFIX" '
      index($1, pre) == 1 {
        g = 0; if (match($3, /gpu[^,]*:[0-9]+/)) { s = substr($3, RSTART, RLENGTH); sub(/.*:/, "", s); g = s + 0 }
        t = $2; d = 0; if (index(t, "-")) { split(t, dd, "-"); d = dd[1]; t = dd[2] }
        n = split(t, hms, ":"); sec = (n == 3) ? hms[1] * 3600 + hms[2] * 60 + hms[3] : (n == 2 ? hms[1] * 60 + hms[2] : hms[1] * 60)
        res += g * (d * 86400 + sec) / 3600 }
      END { printf "%.4f", res + 0 }')
    awk -v u="$used" -v r="$res" -v p="$pend" 'BEGIN { printf "%.4f %.4f\n", u, r + p }'
  }
}

if (( STATUS == 1 )); then read -r U R <<<"$(budget_state)"; echo "pilot=${PILOT} consumed=${U} reserved=${R} user_gpus_all_projects=$(user_gpus) cap=${GPU_CAP} budget=${BUDGET_GPU_H}"; exit 0; fi
NEW_GPU_H=$(awk -v s="$(tsec "$TIME")" -v g="$NEED_GPU" 'BEGIN{printf "%.4f", g*s/3600}')
exec 9>"$LOCK"
while true; do
  flock -w 600 9 || { echo "could not acquire submit lock" >&2; exit 4; }
  read -r USED RES <<<"$(budget_state)"
  PROJ=$(awk -v a="$USED" -v b="$RES" -v c="$NEW_GPU_H" 'BEGIN{printf "%.4f", a+b+c}')
  echo "[budget] consumed=${USED} GPU-h  reserved(running/pending)=${RES}  new(max)=${NEW_GPU_H}  projected=${PROJ} / ${BUDGET_GPU_H}"
  if awk -v p="$PROJ" -v b="$BUDGET_GPU_H" 'BEGIN{exit !(p > b)}'; then
    echo "REFUSED: projected GPU-hours exceed the Pilot ${PILOT} budget" >&2; exit 3
  fi
  (( NEED_GPU == 0 )) && break
  UG=$(user_gpus)
  if [[ "$UG" == "ERR" ]]; then echo "REFUSED: squeue failed, cannot verify the global GPU cap" >&2; exit 6; fi
  echo "[gpu-cap] user GPUs (running+pending, all projects) = ${UG}; requested ${NEED_GPU}; cap ${GPU_CAP}"
  if (( UG + NEED_GPU <= GPU_CAP )); then break; fi
  if (( WAIT == 0 )); then echo "REFUSED: global GPU cap reached" >&2; exit 5; fi
  flock -u 9          # v3: release the lock while waiting so CPU submissions are never blocked
  sleep 60
done
# the lock is still held here and is released when this script exits (after sbatch + ledger write)

TEMPLATE=scripts/slurm/gpu_job.sbatch; (( CPU == 1 )) && TEMPLATE=scripts/slurm/cpu_job.sbatch
ARGS=(--parsable --job-name="${PREFIX}${NAME}" --time="$TIME" --partition="$PART")
[[ -n "$DEP" ]] && ARGS+=(--dependency="afterok:${DEP}")
[[ -n "$MEM" ]] && ARGS+=(--mem="$MEM")
[[ -n "$CPUS" ]] && ARGS+=(--cpus-per-task="$CPUS")
[[ -n "$EXCL" ]] && ARGS+=(--exclude="$EXCL")
[[ -n "$NODES" ]] && ARGS+=(--nodelist="$NODES")
mkdir -p logs "$(dirname "$LEDGER")"
JID=$(sbatch "${ARGS[@]}" "$TEMPLATE" "$@")
JID=${JID%%;*}
COMMIT=$(git rev-parse HEAD); DIRTY=$(git status --porcelain --untracked-files=no | wc -l)
[[ -f "$LEDGER" ]] || printf "submitted\tjob_id\tname\tgpus\ttime_limit\tgit_commit\tdirty_files\tconfig_hash\tdependency\tcommand\tlog\n" > "$LEDGER"
printf "%s\t%s\t${PREFIX}%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$(date -Is)" "$JID" "$NAME" "$NEED_GPU" "$TIME" "$COMMIT" "$DIRTY" \
  "${LOOPRANK_CONFIG_HASH:-}" "${DEP:-}" "$*" "logs/slurm-${PREFIX}${NAME}-${JID}.out" >> "$LEDGER"
echo "SUBMITTED ${JID} ${PREFIX}${NAME} gpus=${NEED_GPU} time=${TIME} partition=${PART}"
echo "$JID" > /tmp/looprank-last-job-$USER
