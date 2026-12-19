"""Pilot v3 resource ledger (CPU): every l3-* Slurm job of this account since the v3 start (all states, incl. failed /
cancelled), GPU-h from sacct (allocated GPUs x elapsed), stage attribution by job name, joined with the submission
ledger; account-wide peak GPU concurrency (all projects) from sacct; v3 disk usage. Writes
results/pilot_v3/budget.json and results/pilot_v3/jobs.csv.

  scripts/slurm/submit_v3.sh --cpu --name budget --time 00:10:00 -- scripts/v3_budget.py
"""
import getpass
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES3 = ROOT / "results" / "pilot_v3"
SINCE, PREFIX, BUDGET = "2026-12-19T00:00", "l3-", 20.0
STAGES = [("S14", ("prep", "pytest", "gpu-audit", "fig1", "budget")), ("S15", ("smoke", "an-smoke", "lrsweep")),
          ("S16", ("screen", "an-screen")), ("S17", ("s17",)), ("S18", ("s18",)), ("S19", ("s19",)),
          ("S20", ("s20", "bench", "downstream")), ("report", ("figs", "report"))]


def stage_of(name):
    n = name[len(PREFIX):]
    for st, keys in STAGES:
        if any(n == k or n.startswith(k + "-") or n.startswith(k) for k in keys):
            return st
    return "other"


def sacct(user_only_prefix):
    fmt = "JobID,JobName,Partition,State,Start,End,ElapsedRaw,AllocTRES,NodeList,ExitCode"
    out = subprocess.run(["sacct", "-u", getpass.getuser(), "-S", SINCE, "-X", "-n", "-P", f"--format={fmt}"],
                         capture_output=True, text=True, check=True).stdout
    rows = []
    for line in out.splitlines():
        f = line.split("|")
        if len(f) < 10 or (user_only_prefix and not f[1].startswith(PREFIX)):
            continue
        m = re.search(r"gres/gpu(?::[^=,]*)?=(\d+)", f[7])
        g = int(m.group(1)) if m else 0
        rows.append({"job_id": f[0], "name": f[1], "partition": f[2], "state": f[3], "start": f[4], "end": f[5],
                     "elapsed_s": int(f[6] or 0), "gpus": g, "gpu_h": g * int(f[6] or 0) / 3600, "node": f[8], "exit": f[9]})
    return pd.DataFrame(rows)


def peak(df):
    ev = []
    for r in df[df.gpus > 0].itertuples():
        if r.start and r.start not in ("Unknown", "None"):
            ev.append((r.start, r.gpus))
            ev.append((r.end if r.end and r.end != "Unknown" else "9999", -r.gpus))
    cur = pk = 0
    for _, d in sorted(ev, key=lambda x: (x[0], x[1])):
        cur += d
        pk = max(pk, cur)
    return pk


def du(p):
    try:
        return int(subprocess.run(["du", "-sb", "-L", str(p)], capture_output=True, text=True, timeout=600).stdout.split()[0])
    except Exception:
        return None


def main():
    df = sacct(True)
    df["stage"] = df.name.map(stage_of)
    led = pd.read_csv(RES3 / "submissions.tsv", sep="\t", dtype=str)
    df = df.merge(led[["job_id", "command", "git_commit"]], on="job_id", how="left")
    df.to_csv(RES3 / "jobs.csv", index=False)
    gpu = df[df.gpus > 0]
    alljobs = sacct(False)
    disk = {k: du(ROOT / p) for k, p in {"cache_pilot_v3": "cache/pilot_v3", "raw_fineweb_edu": "data/raw/fineweb_edu",
                                          "raw_lambada": "data/raw/lambada", "raw_blimp": "data/raw/blimp",
                                          "raw_tokenizer": "data/raw/tok_llama2_32k", "results_pilot_v3": "results/pilot_v3"}.items()}
    summary = {
        "budget_gpu_h": BUDGET, "consumed_gpu_h": round(float(gpu.gpu_h.sum()), 4),
        "remaining_gpu_h": round(BUDGET - float(gpu.gpu_h.sum()), 4),
        "by_stage_gpu_h": gpu.groupby("stage").gpu_h.sum().round(4).to_dict(),
        "n_jobs": len(df), "n_gpu_jobs": len(gpu), "n_cpu_jobs": int((df.gpus == 0).sum()),
        "by_state_gpu_h": gpu.groupby(gpu.state.str.split().str[0]).gpu_h.sum().round(4).to_dict(),
        "failed_or_cancelled": df[~df.state.str.startswith(("COMPLETED", "RUNNING", "PENDING"))][["job_id", "name", "state", "gpu_h"]].to_dict("records"),
        "peak_concurrent_gpus_this_pilot": peak(df),
        "peak_concurrent_gpus_account_all_projects_since_start": peak(alljobs),
        "max_concurrent_gpus_note": "enforced at submission by scripts/slurm/submit.sh (all projects, running+pending <= 2)",
        "partitions": sorted(df.partition.unique().tolist()),
        "disk_bytes": disk, "disk_total_gb": round(sum(v for v in disk.values() if v) / 1e9, 2), "disk_cap_gb": 60,
        "gpu_jobs": gpu[["job_id", "name", "stage", "state", "elapsed_s", "gpus", "gpu_h"]].round(4).to_dict("records"),
    }
    (RES3 / "budget.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "gpu_jobs"}, indent=1, default=str))


if __name__ == "__main__":
    main()
