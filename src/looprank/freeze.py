"""Frozen confirmation configuration: canonical hashing, recording and verification at job start."""
from __future__ import annotations

import json
from pathlib import Path

from .common import ROOT, git_commit, sha256_file, sha256_json


def canonical_hash(cfg: dict) -> str:
    """sha256 of the canonical JSON of the config *without* its own 'freeze' block."""
    c = {k: v for k, v in cfg.items() if k != "freeze"}
    return sha256_json(c)


def write_frozen(cfg: dict, path) -> dict:
    """Write cfg with a 'freeze' block {sha256, frozen_at_commit}; also write <path>.sha256 (file hash)."""
    path = Path(path)
    cfg = dict(cfg)
    cfg["freeze"] = {"config_sha256": canonical_hash(cfg), "code_commit_at_freeze": git_commit()["commit"]}
    path.write_text(json.dumps(cfg, indent=1, sort_keys=True) + "\n")
    Path(str(path) + ".sha256").write_text(sha256_file(path) + "  " + path.name + "\n")
    return cfg


def verify_frozen(path, require_clean=True) -> dict:
    """Load a frozen config, re-verify the canonical hash and the recorded file hash; refuse on mismatch.
    Also refuses to run on a dirty tracked tree (the job's code must be a committed version)."""
    path = Path(path)
    cfg = json.loads(path.read_text())
    want_file = Path(str(path) + ".sha256").read_text().split()[0]
    got_file = sha256_file(path)
    if want_file != got_file:
        raise RuntimeError(f"frozen config file hash mismatch: {got_file} != {want_file}")
    if canonical_hash(cfg) != cfg["freeze"]["config_sha256"]:
        raise RuntimeError("frozen config canonical hash mismatch (config edited after freezing)")
    g = git_commit()
    dirty = code_dirty()
    if require_clean and dirty:
        raise RuntimeError(f"refusing to run confirmation with uncommitted code/config changes: {dirty}")
    return {"config": cfg, "file_sha256": got_file, "run_commit": g.get("commit"), "code_dirty": dirty}


CODE_PATHS = ("src", "scripts", "configs", "tests", "requirements.txt")


def code_dirty() -> list:
    """Uncommitted (modified or untracked) files under the code/config paths. Logs and results are excluded:
    they legitimately change while jobs run and do not affect what the confirmation code computes."""
    import subprocess

    out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", *CODE_PATHS], cwd=ROOT,
                         capture_output=True, text=True).stdout
    return [x for x in out.splitlines() if x.strip()]


def rel(path) -> str:
    return str(Path(path).resolve().relative_to(ROOT))
