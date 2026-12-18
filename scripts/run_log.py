"""Run log + GPU budget accounting (CPU): every lr-* Slurm job of this Pilot since the start, from sacct.
GPU-hours = allocated GPUs × elapsed (failed / cancelled / debug jobs included).
  scripts/slurm/submit.sh --cpu --name runlog --time 00:05:00 -- scripts/run_log.py
Writes results/pilot_v1/budget.json and results/pilot_v1/RUN_LOG.md.
"""
import csv
import io
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank.common import RES, write_json  # noqa: E402

SINCE = "2026-12-19T00:00"
BUDGET = 10.0


def secs(s):
    if not s:
        return 0
    d = 0
    if "-" in s:
        d, s = s.split("-")
        d = int(d)
    p = [int(x) for x in s.split(":")]
    while len(p) < 3:
        p.insert(0, 0)
    return d * 86400 + p[0] * 3600 + p[1] * 60 + p[2]


def main():
    user = os.environ.get("USER")
    out = subprocess.run(["sacct", "-u", user, "-S", SINCE, "-X", "-P", "-n", "-o",
                          "JobID,JobName,State,Elapsed,AllocTRES,NodeList,Start,End,Timelimit"],
                         capture_output=True, text=True).stdout
    rows = []
    for r in csv.reader(io.StringIO(out), delimiter="|"):
        if len(r) < 9 or not r[1].startswith("lr-"):
            continue
        tres = dict(x.split("=", 1) for x in r[4].split(",") if "=" in x)
        g = int(tres.get("gres/gpu", 0))
        e = secs(r[3])
        rows.append({"job": r[0], "name": r[1], "state": r[2], "elapsed_s": e, "gpus": g, "gpu_h": g * e / 3600,
                     "node": r[5], "start": r[6], "end": r[7], "time_limit": r[8]})
    tot = sum(x["gpu_h"] for x in rows)
    by_state = {}
    for x in rows:
        s = x["state"].split()[0]
        by_state[s] = by_state.get(s, 0) + x["gpu_h"]
    write_json(RES / "budget.json", {"since": SINCE, "budget_gpu_h": BUDGET, "gpu_h_total": tot, "gpu_h_by_state": by_state,
                                     "n_jobs": len(rows), "n_gpu_jobs": sum(x["gpus"] > 0 for x in rows),
                                     "cpu_job_hours": sum(x["elapsed_s"] for x in rows if x["gpus"] == 0) / 3600, "jobs": rows})
    lines = ["# LoopRank Pilot v1 — run log", "",
             f"Generated from `sacct` (all `lr-*` jobs since {SINCE}). GPU-h = allocated GPUs × elapsed; failed, cancelled "
             f"and debug jobs are included. Total **{tot:.3f} GPU-h** of the {BUDGET} GPU-h budget.", "",
             "| job | name | state | elapsed | GPUs | GPU-h | node |", "|---|---|---|---|---|---|---|"]
    for x in rows:
        lines.append(f"| {x['job']} | {x['name']} | {x['state']} | {x['elapsed_s'] // 60}m{x['elapsed_s'] % 60:02d}s | "
                     f"{x['gpus']} | {x['gpu_h']:.3f} | {x['node']} |")
    (RES / "RUN_LOG.md").write_text("\n".join(lines) + "\n")
    print(f"{len(rows)} jobs, {tot:.3f} GPU-h", by_state)


if __name__ == "__main__":
    main()
