"""Paths, seeds, hashing and environment records shared by every LoopRank script."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("LOOPRANK_ROOT", Path(__file__).resolve().parents[2]))
RES = ROOT / "results" / "pilot_v1"
CACHE = ROOT / "cache" / "pilot_v1"
FIG = ROOT / "figures" / "v1"
DATA = ROOT / "data" / "processed"
MANIFESTS = ROOT / "manifests"
MASTER_SEED = 20261219
# Pilot v2 (PILOT_V2_PLAN.md): separate result / cache / figure trees; v1 paths above are unchanged.
RES2 = ROOT / "results" / "pilot_v2"
CACHE2 = ROOT / "cache" / "pilot_v2"
FIG2 = ROOT / "figures" / "v2"


def seed_for(*parts) -> int:
    """Deterministic 63-bit seed from a namespace tuple (independent streams per purpose)."""
    h = hashlib.sha256(json.dumps([str(p) for p in parts]).encode()).digest()
    ss = np.random.SeedSequence([MASTER_SEED, int.from_bytes(h[:8], "little")])
    return int(ss.generate_state(1, dtype=np.uint64)[0] >> 1)


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def git_commit() -> dict:
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        d = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True,
                           text=True).stdout.strip()
        return {"commit": c, "dirty_files": [x for x in d.splitlines() if x]}
    except Exception as e:  # pragma: no cover
        return {"commit": None, "error": str(e)}


def env_record() -> dict:
    import torch

    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "host": platform.node(), "python": platform.python_version(),
           "numpy": np.__version__, "torch": torch.__version__, "torch_cuda": torch.version.cuda,
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_job_name": os.environ.get("SLURM_JOB_NAME"),
           "git": git_commit()}
    try:
        import transformers

        rec["transformers"] = transformers.__version__
    except Exception:
        pass
    if torch.cuda.is_available():
        rec["gpu"] = torch.cuda.get_device_name(0)
        rec["gpu_count_visible"] = torch.cuda.device_count()
        rec["cudnn"] = torch.backends.cudnn.version()
        try:
            rec["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                           capture_output=True, text=True).stdout.strip().splitlines()[0]
        except Exception:
            pass
    return rec


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_default))
    tmp.replace(path)


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def job_info(extra: dict | None = None) -> dict:
    """Per-job record (env + peak GPU memory) written to logs/jobs/<jobid>.json at the end of a job."""
    import torch

    info = {"env": env_record()}
    if torch.cuda.is_available():
        info["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
    if extra:
        info.update(extra)
    jid = os.environ.get("SLURM_JOB_ID", "local")
    write_json(ROOT / "logs" / "jobs" / f"{jid}.json", info)
    return info
