"""Pilot v5 manifest of large local (uncommitted) artifacts (CPU): every file under cache/pilot_v5 (checkpoints, data,
mechanism caches) and every *.npz under results/pilot_v5 (per-document NLL, probe correctness, donor arrays), with
size, sha256 and the command that generates it. Output: manifests/pilot_v5/artifacts.json.

    scripts/slurm/submit_v5.sh --cpu --name manifest --time 00:30:00 -- scripts/v5_artifact_manifest.py
"""
import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "manifests" / "pilot_v5" / "artifacts.json"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def generator(rel):
    parts = Path(rel).parts
    if rel.startswith("cache/pilot_v5/ckpt/"):
        stage, run = parts[3], parts[4]
        return f"scripts/v5_train.py configs/pilot_v5/runs/{stage}/{run}.json"
    if rel.startswith("cache/pilot_v5/data/"):
        return "scripts/v5_prep_data.py (job l5-prep, manifests/pilot_v5/data_manifest.json)"
    if rel.startswith("cache/pilot_v5/mech/"):
        return "scripts/v5_sense_lexicon.py (P6 sense samples, configs/pilot_v5/sense_lexicon.json)"
    if "/mechanism/" in rel:
        return "scripts/v5_mechanism.py " + ("donor" if "/donor" in rel else "probe") + " (see logs/queue_*.sh, RUN_LOG)"
    if rel.startswith(("results/pilot_v5/confirm/", "results/pilot_v5/confirm1b/")):
        return "scripts/v5_eval.py --freeze configs/pilot_v5/confirm.json --sets confirm5,cross5 --out confirm"
    if rel.startswith("results/pilot_v5/reuse_"):
        return "scripts/v5_eval.py --src <pv>:<stage> --prefix-src --sets dev5 (RUN_LOG)"
    if len(parts) > 3 and parts[2] in ("screen", "train1b", "train3b"):
        return f"scripts/v5_train.py configs/pilot_v5/runs/{parts[2]}/{parts[3]}.json (evaluation during training)"
    return ""


def main():
    t0 = time.time()
    files = sorted(p for p in (ROOT / "cache" / "pilot_v5").resolve().rglob("*") if p.is_file())
    real = (ROOT / "cache" / "pilot_v5").resolve()
    rows = []
    for p in files:
        rel = "cache/pilot_v5/" + str(p.relative_to(real))
        rows.append({"path": rel, "real_path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p),
                     "generated_by": generator(rel)})
    for p in sorted((ROOT / "results" / "pilot_v5").rglob("*.npz")):
        rel = str(p.relative_to(ROOT))
        rows.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha256(p), "generated_by": generator(rel)})
    tot = sum(r["bytes"] for r in rows)
    OUT.write_text(json.dumps({"n_files": len(rows), "total_bytes": tot, "total_gb": round(tot / 1e9, 3),
                               "generated_s": round(time.time() - t0, 1), "files": rows}, indent=1))
    print(f"{len(rows)} files, {tot / 1e9:.2f} GB, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
