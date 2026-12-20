"""Pilot v4 confirmation freeze (CPU; PILOT_V4_PLAN.md §9). Writes configs/pilot_v4/confirm.json:
  - every checkpoint evaluated on confirm4 / cross4 with its sha256 (3B Stage 24 finals, seeds 3–5; the 1B Stage 23 /
    v3 Stage 18 finals needed for Decision B fallback and E.1, seeds 0–2), plus training status;
  - sha256 of the evaluation data (confirm4, cross4) and of stat4 / dev4 (mechanism, selection);
  - sha256 of the analysis code; the selection outcome and the decision rules (PLAN §10, R3; unchanged).
Must be committed and pushed BEFORE any confirm4 / cross4 evaluation. Every confirmation job re-hashes at start.

    scripts/v4_freeze.py            # write the freeze
    scripts/v4_freeze.py --verify   # re-hash every frozen file
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CK4, CK3 = ROOT / "cache" / "pilot_v4" / "ckpt", ROOT / "cache" / "pilot_v3" / "ckpt"
RES4, RES3 = ROOT / "results" / "pilot_v4", ROOT / "results" / "pilot_v3"
FZ = ROOT / "configs" / "pilot_v4" / "confirm.json"
CODE = ["scripts/v4_eval.py", "scripts/v4_analyze_s24.py", "src/looprank/pretrain/stats4.py",
        "src/looprank/pretrain/stats3.py", "src/looprank/stats.py", "src/looprank/pretrain/train.py",
        "src/looprank/pretrain/model.py", "src/looprank/pretrain/data.py", "scripts/v4_mechanism.py"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def status(res, stage, name):
    p = res / stage / name / "summary.json"
    return json.loads(p.read_text())["status"] if p.exists() else "MISSING"


def verify():
    fz = json.loads(FZ.read_text())
    bad, n = [], 0
    for m in fz["models"]:
        n += 1
        if sha(m["ckpt"]) != m["ckpt_sha256"]:
            bad.append(m["name"])
    for m in fz.get("mech_ckpts", []):
        n += 1
        if sha(m["ckpt"]) != m["ckpt_sha256"]:
            bad.append(m["name"] + ":" + m["tag"])
    for k, v in fz["data"].items():
        n += 1
        if sha(ROOT / v["file"]) != v["sha256"]:
            bad.append(k)
    print(f"verified {n} files; mismatches: {bad}")
    return 1 if bad else 0


def main():
    if "--verify" in sys.argv:
        return verify()
    sel = json.loads((RES4 / "analysis" / "s23_selection.json").read_text())
    fm = "A3-FM" if sel["primary"] == "S256" else "A3-FM-B256"
    models, problems = [], []
    for s in (3, 4, 5):
        for a, role in ((sel["primary"], "primary"), ("A4", "baseline"), (fm, "matched-FLOPs baseline"),
                        (sel["secondary"], "secondary")):
            n = f"{a}-s{s}"
            ck = CK4 / "s24" / n / "final.pt"
            st = status(RES4, "s24", n)
            if st != "COMPLETED" or not ck.exists():
                problems.append((n, st))
                continue
            models.append({"name": n, "set": "3B", "config": a, "seed": s, "role": role, "ckpt": str(ck),
                           "ckpt_sha256": sha(ck), "train_status": st, "out": "confirm"})
    for s in (0, 1, 2):                                   # 1B: Decision B fallback, E.1 (S256 vs A2), 1B secondary evidence
        for a, src in (("S256", "v4"), ("D256", "v4"), ("B256", "v3"), ("A4", "v3"), ("A3-FM", "v3"), ("A2", "v3")):
            n = f"{a}-s{s}"
            ck = (CK4 / "s23" if src == "v4" else CK3 / "s18") / n / "final.pt"
            st = status(RES4 if src == "v4" else RES3, "s23" if src == "v4" else "s18", n)
            if st != "COMPLETED" or not ck.exists():
                problems.append((n, st))
                continue
            models.append({"name": n, "set": "1B", "config": a, "seed": s, "role": "1B", "ckpt": str(ck),
                           "ckpt_sha256": sha(ck), "train_status": st, "out": "confirm1b"})
    # Stage 25 gradient diagnostics (PLAN §7.3): the 1B-token intermediate model-only checkpoints of the 3B runs
    mech = []
    for s in (3, 4, 5):
        for a in ("A4", "B256", "S256"):
            ck = CK4 / "s24" / f"{a}-s{s}" / "model_tok1000M.pt"
            if ck.exists() and status(RES4, "s24", f"{a}-s{s}") == "COMPLETED":
                mech.append({"name": f"{a}-s{s}", "tag": "model_tok1000M", "ckpt": str(ck), "ckpt_sha256": sha(ck)})
            else:
                problems.append((f"{a}-s{s}:model_tok1000M", "MISSING"))
    man = json.loads((ROOT / "manifests" / "pilot_v4" / "data_manifest.json").read_text())
    data = {}
    for k in ("confirm4", "cross4", "stat4", "dev4"):
        f = ROOT / "cache" / "pilot_v4" / "data" / f"{k}.npz"
        data[k] = {"file": str(f.relative_to(ROOT)), "sha256": sha(f),
                   "manifest_sha256": man["sets"].get(k, {}).get("sha256")}
        assert data[k]["sha256"] == data[k]["manifest_sha256"], k
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    fz = {"frozen": True, "git_head_at_freeze": git, "selection": sel, "fm": fm, "models": models, "mech_ckpts": mech,
          "problems": problems,
          "data": data, "code_sha256": {c: sha(ROOT / c) for c in CODE},
          "rules": "PILOT_V4_PLAN.md §9 (statistics), §10 Decisions B, C, D, E.1 (unchanged since R0), R3 (Stage 24 tests); "
                   "implemented in scripts/v4_analyze_s24.py --confirm",
          "main_comparisons": [f"{sel['primary']} vs A4 (Decision C)", f"{sel['primary']} vs {fm} (Decision D)",
                               "S256 vs B256 (Decision B, TOST ±0.5% / ±1%)", "S256 vs A2 at 1B (Decision E.1)"],
          "evaluation": "confirm4 + cross4 on final checkpoints; scripts/v4_eval.py --freeze configs/pilot_v4/confirm.json "
                        "(3B -> results/pilot_v4/confirm, 1B -> results/pilot_v4/confirm1b)"}
    FZ.write_text(json.dumps(fz, indent=1))
    print(json.dumps({"n_models": len(models), "problems": problems, "selection": sel}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
