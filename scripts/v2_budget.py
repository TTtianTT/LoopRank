"""Pilot v2 resource ledger (CPU): every l2-* Slurm job of this account since the v2 start (all states, incl. failed /
cancelled), GPU-h from sacct (allocated GPUs × elapsed), joined with the submission ledger. Writes
results/pilot_v2/budget.json and results/pilot_v2/jobs.csv.

  scripts/slurm/submit_v2.sh --cpu --name budget --time 00:05:00 -- scripts/v2_budget.py
"""
import getpass
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank.common import RES2, write_json  # noqa: E402

SINCE, PREFIX, BUDGET = "2026-12-19T00:00", "l2-", 8.0


def main():
    fmt = "JobID,JobName,Partition,State,Start,End,ElapsedRaw,AllocTRES,NodeList,ExitCode"
    out = subprocess.run(["sacct", "-u", getpass.getuser(), "-S", SINCE, "-X", "-n", "-P", f"--format={fmt}"],
                         capture_output=True, text=True, check=True).stdout
    rows = []
    for line in out.splitlines():
        f = line.split("|")
        if len(f) < 10 or not f[1].startswith(PREFIX):
            continue
        m = re.search(r"gres/gpu(?::[^=,]*)?=(\d+)", f[7])
        g = int(m.group(1)) if m else 0
        rows.append({"job_id": f[0], "name": f[1], "partition": f[2], "state": f[3], "start": f[4], "end": f[5],
                     "elapsed_s": int(f[6] or 0), "gpus": g, "gpu_h": g * int(f[6] or 0) / 3600, "node": f[8], "exit": f[9]})
    df = pd.DataFrame(rows)
    led = pd.read_csv(RES2 / "submissions.tsv", sep="\t", dtype=str)
    df = df.merge(led[["job_id", "command", "git_commit"]], on="job_id", how="left")
    df.to_csv(RES2 / "jobs.csv", index=False)
    gpu = df[df.gpus > 0]
    summary = {
        "budget_gpu_h": BUDGET, "consumed_gpu_h": round(float(gpu.gpu_h.sum()), 4),
        "remaining_gpu_h": round(BUDGET - float(gpu.gpu_h.sum()), 4),
        "n_jobs": len(df), "n_gpu_jobs": len(gpu), "n_cpu_jobs": int((df.gpus == 0).sum()),
        "by_state_gpu_h": gpu.groupby(gpu.state.str.split().str[0]).gpu_h.sum().round(4).to_dict(),
        "failed_or_cancelled": df[~df.state.str.startswith(("COMPLETED", "RUNNING", "PENDING"))][["job_id", "name", "state", "gpu_h"]].to_dict("records"),
        "max_concurrent_gpus_note": "enforced at submission by scripts/slurm/submit.sh (all projects, running+pending <= 2)",
        "partitions": sorted(df.partition.unique().tolist()),
        "gpu_jobs": gpu[["job_id", "name", "state", "elapsed_s", "gpus", "gpu_h"]].round(4).to_dict("records"),
    }
    # peak concurrency of this pilot's GPU jobs (from start/end times)
    ev = []
    for r in gpu.itertuples():
        if r.start and r.start != "Unknown":
            ev.append((r.start, r.gpus))
            if r.end and r.end != "Unknown":
                ev.append((r.end, -r.gpus))
    cur = peak = 0
    for _, d in sorted(ev, key=lambda x: (x[0], x[1])):
        cur += d
        peak = max(peak, cur)
    summary["peak_concurrent_gpus_this_pilot"] = peak
    write_json(RES2 / "budget.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "gpu_jobs"}, indent=1))


if __name__ == "__main__":
    main()
