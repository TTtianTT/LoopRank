"""Run several Pilot v2 scripts one after another inside ONE Slurm allocation (same interpreter, same GPU).
Each step is a separate process (so GPU memory is released between steps); a failing step is recorded and the chain
continues. Used to batch short GPU jobs behind a single submission.

  scripts/slurm/submit_v2.sh --name chainA --time 00:45:00 -- scripts/v2_chain.py \
      "scripts/v2_sweep.py --set dev2 --families s9upd --tag s9upd" "scripts/v2_traj.py --set dev2"
"""
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    steps = sys.argv[1:]
    log = []
    for s in steps:
        t = time.time()
        print(f"=== STEP {s}", flush=True)
        rc = subprocess.run([sys.executable, *shlex.split(s)], cwd=ROOT, env=os.environ.copy()).returncode
        log.append({"step": s, "rc": rc, "seconds": time.time() - t})
        print(f"=== END rc={rc} {time.time() - t:.0f}s", flush=True)
    jid = os.environ.get("SLURM_JOB_ID", "local")
    out = ROOT / "results" / "pilot_v2" / "chains"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"chain_{jid}.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log))


if __name__ == "__main__":
    main()
