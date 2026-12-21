"""Pilot v5 freezes (CPU; PILOT_V5_PLAN.md §11.3).

    scripts/v5_freeze.py plan  --p0 R3 --p0-lr 1e-3 --soft HA-lc,... --p1b <desc> [...]   -> configs/pilot_v5/confirm_plan.json
    scripts/v5_freeze.py confirm                                                          -> configs/pilot_v5/confirm.json
    scripts/v5_freeze.py verify                                                           re-hash every frozen file

Freeze 1 (plan): the selected baselines, per-architecture LRs, seeds, 3B matrix, primary metric, decision rules, sha256 of
the analysis code, of the data manifest and of confirm5 / cross5, and a check that no submitted job so far named
confirm5 or cross5 in its command (ledger results/pilot_v5/submissions.tsv). Must be pushed before any 3B submission.
Freeze 2 (confirm): sha256 + training status of every checkpoint to be evaluated on confirm5 / cross5 (3B finals seeds
3-5, 1B finals seeds 0-2) and of the Stage 32 time-course checkpoints; data and code sha256. Must be pushed before any
confirm5 / cross5 evaluation; every confirmation job re-hashes at start.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CK = {"v3": ROOT / "cache" / "pilot_v3" / "ckpt", "v4": ROOT / "cache" / "pilot_v4" / "ckpt",
      "v5": ROOT / "cache" / "pilot_v5" / "ckpt"}
RS = {"v3": ROOT / "results" / "pilot_v3", "v4": ROOT / "results" / "pilot_v4", "v5": ROOT / "results" / "pilot_v5"}
FZ1 = ROOT / "configs" / "pilot_v5" / "confirm_plan.json"
FZ2 = ROOT / "configs" / "pilot_v5" / "confirm.json"
CODE = ["scripts/v5_eval.py", "scripts/v5_analyze_confirm.py", "scripts/v5_analyze_mech.py", "scripts/v5_mechanism.py",
        "src/looprank/pretrain/stats5.py", "src/looprank/pretrain/stats4.py", "src/looprank/pretrain/stats3.py",
        "src/looprank/stats.py", "src/looprank/pretrain/train.py", "src/looprank/pretrain/model.py",
        "src/looprank/pretrain/data.py"]
DATA = ["confirm5", "cross5", "stat5", "probe5", "dev5"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def git_head():
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()


def data_block():
    man = json.loads((ROOT / "manifests" / "pilot_v5" / "data_manifest.json").read_text())
    out = {}
    for k in DATA:
        f = ROOT / "cache" / "pilot_v5" / "data" / f"{k}.npz"
        out[k] = {"file": str(f.relative_to(ROOT)), "sha256": sha(f), "manifest_sha256": man["sets"][k]["sha256"]}
        assert out[k]["sha256"] == out[k]["manifest_sha256"], k
    return out


def status(pv, stage, name):
    p = RS[pv] / stage / name / "summary.json"
    return json.loads(p.read_text())["status"] if p.exists() else "MISSING"


def plan(a):
    led = (ROOT / "results" / "pilot_v5" / "submissions.tsv").read_text()
    touched = [l for l in led.splitlines() if ("confirm5" in l or "cross5" in l) and "v5_freeze" not in l]
    assert not touched, f"a job already named confirm5/cross5: {touched}"
    sel = {"P0": a.p0, "P0_lr": a.p0_lr, "soft_controls": a.soft.split(","), "P1a": "A3-FM-S (57,867 steps)",
           "P1b": a.p1b, "lr": json.loads(a.lr_json), "conditional_runs": a.conditional.split(",") if a.conditional else []}
    fz = {"frozen": True, "kind": "freeze 1 (PILOT_V5_PLAN.md §11.3)", "git_head_at_freeze": git_head(),
          "selection": sel, "selection_source": ["results/pilot_v5/analysis/screen.json",
                                                 "results/pilot_v5/analysis/train1b_dev5.json"],
          "matrix_3b": a.matrix.split(","), "seeds_3b": [3, 4, 5], "steps_3b": 45776, "data_3b": "train4 (= train5), tag 4",
          "primary_metric": "token-weighted NLL on confirm5; relative PPL = exp(dNLL) - 1; cross5 replication",
          "decision_rules": "PILOT_V5_PLAN.md §11.2 (A-G) as of this commit; implemented in scripts/v5_analyze_confirm.py "
                            "(A-D, F) and scripts/v5_analyze_mech.py (E)",
          "no_job_read_confirm5_cross5": True, "data": data_block(),
          "data_manifest_sha256": sha(ROOT / "manifests" / "pilot_v5" / "data_manifest.json"),
          "code_sha256": {c: sha(ROOT / c) for c in CODE}}
    FZ1.write_text(json.dumps(fz, indent=1))
    print(json.dumps(sel, indent=1))


def add(models, problems, pv, stage, name, role, out, tag="final"):
    ck = CK[pv] / stage / name / f"{tag}.pt"
    st = status(pv, stage, name)
    if st != "COMPLETED" or not ck.exists():
        problems.append((f"{pv}:{stage}/{name}", st))
        return
    models.append({"name": name, "src": f"{pv}:{stage}", "role": role, "ckpt": str(ck), "ckpt_sha256": sha(ck),
                   "train_status": st, "out": out, "tag": tag})


def confirm(a):
    fz1 = json.loads(FZ1.read_text())
    sel = fz1["selection"]
    models, problems, mech = [], [], []
    for s in (3, 4, 5):
        for n in ("S256", "A4", "B256", "A3-FM-B256"):
            add(models, problems, "v4", "s24", f"{n}-s{s}", "3B reused (new evaluation)", "confirm")
        for n in fz1["matrix_3b"]:
            add(models, problems, "v5", "train3b", f"{n}-s{s}", "3B new training", "confirm")
    for s in (0, 1, 2):
        for n in ("A4", "A3", "A3-FM", "B256", "A2"):
            add(models, problems, "v3", "s18", f"{n}-s{s}", "1B reused", "confirm1b")
        add(models, problems, "v4", "s23", f"S256-s{s}", "1B reused", "confirm1b")
    for d in sorted((RS["v5"] / "train1b").glob("*-s*")):
        add(models, problems, "v5", "train1b", d.name, "1B v5", "confirm1b")
    # Stage 32 time-course checkpoints (model-only): v4 s24 model_tok1000M + stable_end; v5 3B intermediate
    for s in (3, 4, 5):
        for n in ("A4", "B256", "S256"):
            for tag in ("model_tok1000M", "stable_end"):
                ck = CK["v4"] / "s24" / f"{n}-s{s}" / f"{tag}.pt"
                if ck.exists():
                    mech.append({"name": f"{n}-s{s}", "tag": tag, "ckpt": str(ck), "ckpt_sha256": sha(ck)})
        for n in fz1["matrix_3b"]:
            for ck in sorted((CK["v5"] / "train3b" / f"{n}-s{s}").glob("*.pt")):
                if ck.stem != "final":
                    mech.append({"name": f"{n}-s{s}", "tag": ck.stem, "ckpt": str(ck), "ckpt_sha256": sha(ck)})
    fz = {"frozen": True, "kind": "freeze 2 (PILOT_V5_PLAN.md §11.3)", "git_head_at_freeze": git_head(),
          "freeze1_sha256": sha(FZ1), "selection": sel, "models": models, "mech_ckpts": mech, "problems": problems,
          "data": data_block(), "data_sha256": {k: v["sha256"] for k, v in data_block().items()},
          "code_sha256": {c: sha(ROOT / c) for c in CODE},
          "evaluation": "scripts/v5_eval.py --freeze configs/pilot_v5/confirm.json --sets confirm5,cross5 (3B -> "
                        "results/pilot_v5/confirm, 1B -> results/pilot_v5/confirm1b); scripts/v5_analyze_confirm.py"}
    FZ2.write_text(json.dumps(fz, indent=1))
    print(json.dumps({"n_models": len(models), "n_mech": len(mech), "problems": problems}, indent=1))


def verify():
    bad, n = [], 0
    for f in (FZ1, FZ2):
        if not f.exists():
            continue
        fz = json.loads(f.read_text())
        for m in fz.get("models", []) + fz.get("mech_ckpts", []):
            n += 1
            if sha(m["ckpt"]) != m["ckpt_sha256"]:
                bad.append(m["name"])
        for k, v in fz["data"].items():
            n += 1
            if sha(ROOT / v["file"]) != v["sha256"]:
                bad.append(k)
    print(f"verified {n} files; mismatches: {bad}")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["plan", "confirm", "verify"])
    ap.add_argument("--p0", default="R3")
    ap.add_argument("--p0-lr", default="1e-3")
    ap.add_argument("--soft", default="")
    ap.add_argument("--p1b", default="")
    ap.add_argument("--lr-json", default="{}")
    ap.add_argument("--matrix", default="R3,A3-FM-S")
    ap.add_argument("--conditional", default="")
    a = ap.parse_args()
    if a.what == "plan":
        return plan(a)
    if a.what == "confirm":
        return confirm(a)
    return verify()


if __name__ == "__main__":
    sys.exit(main())
