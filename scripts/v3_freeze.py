"""Pilot v3 confirmation freeze (CPU): writes configs/pilot_v3/confirm.json with the exact list of models evaluated on
confirm3 / cross3, every checkpoint / frame file with its sha256, the per-run training status, the decision rules
reference (PILOT_V3_PLAN.md §13–§14, unchanged) and the analyses to run. Must be committed and pushed BEFORE any
confirm3 / cross3 evaluation.

    scripts/v3_freeze.py            # write the freeze
    scripts/v3_freeze.py --verify   # re-hash every frozen file
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "cache" / "pilot_v3" / "ckpt" / "s18"
RES = ROOT / "results" / "pilot_v3" / "s18"
SEEDS = (0, 1, 2)
MAIN = ["A4", "A3", "A3-FM", "A2", "B64", "C64", "D64", "B16"]          # rule-selected (R3)
EXPLORATORY = ["B256"]                                                   # R3 exploratory, all seeds
LR_ROBUST = ["A4lr6e-4-s0", "B64lr6e-4-s0"]                              # R3 exploratory, seed 0


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def status(name):
    p = RES / name / "summary.json"
    return json.loads(p.read_text())["status"] if p.exists() else "MISSING"


def verify():
    """Re-hash every frozen file and compare with configs/pilot_v3/confirm.json (run at the start of each confirmation job)."""
    fz = json.loads((ROOT / "configs" / "pilot_v3" / "confirm.json").read_text())
    bad, n = [], 0
    for m in fz["models"]:
        for key in ("ckpt", "frame"):
            if m.get(key):
                n += 1
                if sha(m[key]) != m[key + "_sha256"]:
                    bad.append((m["name"], key))
    print(f"verified {n} files; mismatches: {bad}")
    return 1 if bad else 0


def main():
    if "--verify" in sys.argv:
        return verify()
    models, problems = [], []
    for s in SEEDS:
        for a in MAIN + EXPLORATORY:
            n = f"{a}-s{s}"
            ck = CK / n / "final.pt"
            st = status(n)
            if st != "COMPLETED" or not ck.exists():
                problems.append((n, st))
                continue
            models.append({"name": n, "config": a, "seed": s, "role": "exploratory" if a in EXPLORATORY else "main",
                           "ckpt": str(ck), "ckpt_sha256": sha(ck), "train_status": st})
        a4 = CK / f"A4-s{s}" / "final.pt"
        for nm, fr, kind in ((f"P1-r64-s{s}", CK / f"U_pca_r64_A4-s{s}_final.npy", "P1"),
                             (f"P2-r64-s{s}", CK / f"P2-r64-s{s}_U.pt", "P2")):
            if a4.exists() and fr.exists():
                models.append({"name": nm, "config": kind, "seed": s, "role": "main", "ckpt": str(a4), "ckpt_sha256": sha(a4),
                               "frame": str(fr), "frame_sha256": sha(fr), "r": 64})
            else:
                problems.append((nm, "MISSING"))
        n = f"P5-B64-s{s}"
        ck = CK / n / "final.pt"
        if ck.exists() and status(n) == "COMPLETED":
            models.append({"name": n, "config": "P5", "seed": s, "role": "main", "ckpt": str(ck), "ckpt_sha256": sha(ck),
                           "train_status": "COMPLETED"})
        else:
            problems.append((n, status(n)))
    for n in LR_ROBUST:
        ck = CK / n / "final.pt"
        if ck.exists() and status(n) == "COMPLETED":
            models.append({"name": n, "config": n.rsplit("-s", 1)[0], "seed": 0, "role": "exploratory_lr", "ckpt": str(ck),
                           "ckpt_sha256": sha(ck), "train_status": "COMPLETED"})
        else:
            problems.append((n, status(n)))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    fz = {
        "frozen_at_commit_parent": commit,
        "eval_sets": ["confirm3", "cross3"],
        "checkpoint": "final (end of WSD decay); no early stopping, no checkpoint selection",
        "decision_rules": "PILOT_V3_PLAN.md §13–§14 (R0), unchanged by R1–R3",
        "main_comparisons": {
            "A_joint_vs_posthoc": "L4=A4, Lp=P2 (also P1), Lr=B64; reduction = 1-(Lr-L4)/(Lp-L4)",
            "B_feasibility": "B16, B64 vs A4 (relPPL) and vs A3; confirm3 + cross3; state used from Stage 19 D_state",
            "C_gating": "C64 vs B64 (C64-const not in Stage 18 -> at most partial)",
            "D_learned_subspace": "D64 vs B64, TOST ±1 % with 90 % CI",
            "E_input_specific": "Stage 19 interventions on B64 / C64 (confirm3, statistics from stat3)",
            "F_efficiency": "B64 / C64 / D64 / B16 vs A3-FM (equal training FLOPs) + measured throughput / memory",
            "exploratory": "B256 (rank curve), A4/B64 at lr 6e-4 (LR robustness), P5 (late bottleneck), A2 (depth curve)",
        },
        "stage19_models": [m["name"] for m in models if m["config"] in ("B64", "C64", "D64", "B16", "B256")],
        "downstream_models": [m["name"] for m in models if m["config"] in ("A4", "A3", "A3-FM", "A2", "B64", "C64", "D64", "B16", "B256")],
        "statistics": "paired document bootstrap B=2000 (looprank.stats.boot_weights seed), seed-averaged per-doc NLL; "
                      "per-seed point estimates + 3/3 direction rule",
        "commands": [
            "scripts/v3_freeze.py --verify   (start of every confirmation job)",
            "scripts/v3_confirm_eval.py   (all models, confirm3 + cross3, sha256 checked per model)",
            "scripts/v3_confirm_eval.py --only P1-r64-s0,P2-r64-s0,B64-s0 --sets dev3   (reproduction check only)",
            "scripts/v3_interventions.py --ckpts <stage19_models final.pt> --set confirm3 --cross cross3 --stage confirm",
            "scripts/v3_downstream.py --ckpts <downstream_models final.pt> --stage confirm",
            "scripts/v3_analyze_confirm.py ; scripts/v3_figures.py",
        ],
        "models": models,
        "problems": problems,
    }
    out = ROOT / "configs" / "pilot_v3" / "confirm.json"
    out.write_text(json.dumps(fz, indent=1))
    print(f"{len(models)} models frozen; problems: {problems}")


if __name__ == "__main__":
    sys.exit(main())
