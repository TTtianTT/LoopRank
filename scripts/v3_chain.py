"""Run several Pilot v3 python scripts sequentially inside ONE Slurm allocation.

    scripts/v3_chain.py "scripts/a.py --x 1" "scripts/b.py --y 2" [--keep-going]
"""
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
keep = "--keep-going" in sys.argv
rc_all = 0
for cmd in [a for a in sys.argv[1:] if a != "--keep-going"]:
    t0 = time.time()
    print(f"+ {cmd}", flush=True)
    rc = subprocess.run([sys.executable, *shlex.split(cmd)], cwd=ROOT).returncode
    print(f"= rc={rc} {time.time() - t0:.0f}s", flush=True)
    if rc:
        rc_all = rc
        if not keep:
            sys.exit(rc)
sys.exit(rc_all)
