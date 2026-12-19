"""Write Pilot v2 training-job configs (configs/v2_runs/*.json). Pure config generation (no computation).

  python3 scripts/v2_make_runs.py <job-kind> [options]     (prints the files written)

Kinds:
  s10A  --r R --seed S [--t0-only]          M1 T0 (+ T1) on v1 wt_calib_big at the v1 LR (tag v1lr)
  s10B  --r R --seed S [--fams ...]         M1 T2 at the v1 LR + interfaces at the T2 budget (probe-selected LRs)
  s10C  --r R --seed S [--long M1,M3]       M1 T3 at the v1 LR + interfaces at the T3 budget (probe-selected LRs)
  s11   --r R --seed S [--fams ...]         interfaces at the T2 budget only
Run names: <family>-r<r>-<budget>-s<seed>[-v1lr] with budget T0..T3.
"""
import argparse
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "configs" / "v2_runs"
LR_FRAME = 1e-2


# per-family LRs selected by the 200-step es2 probe (PILOT_V2_PLAN.md §13 A2); M1 at the v1 LR keeps the tag "v1lr"
LRF = {"M1": 3e-3, "M2g": 3e-3, "M2d": 3e-3, "M3a": 1e-3, "M3": 1e-3}
LRC = {"M2g": 1e-3, "M2d": 1e-2, "M3": 3e-3}


def run(fam, r, budget, seed, stream, steps, lrc=None, init="pca", tag="", lr_frame=None):
    nm = f"{fam}-r{r}-{budget}-s{seed}{('-' + tag) if tag else ''}"
    lrc = LRC if lrc is None else lrc
    d = {"name": nm, "family": fam, "r": r, "init": init, "stream": stream, "max_steps": steps,
         "lr_frame": lr_frame if lr_frame is not None else LRF.get(fam, LR_FRAME)}
    if fam in lrc:
        d["lr_core"] = lrc[fam]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind")
    ap.add_argument("--r", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lrc", default="")
    ap.add_argument("--long", default="")
    ap.add_argument("--fams", default="M1,M2g,M2d,M3a,M3")
    ap.add_argument("--t0-only", action="store_true")
    ap.add_argument("--group", type=int, default=4)
    a = ap.parse_args()
    lrc = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in a.lrc.split(",") if kv}
    r, s = a.r, a.seed
    lrc = lrc or None
    B = [{"key": "B", "dataset": "train2", "seed": s, "bs": 8}]
    if a.kind == "s10A":       # pre-registered v1 configuration (frame LR 1e-2)
        runs = [run("M1", r, "T0", s, "A", 1000, lr_frame=LR_FRAME, tag="v1lr")]
        if not a.t0_only:
            runs.append(run("M1", r, "T1", s, "A", 4000, lr_frame=LR_FRAME, tag="v1lr"))
        cfg = {"job": f"s10A-r{r}-s{s}", "streams": [{"key": "A", "dataset": "wt_calib_big", "seed": s, "bs": 8}], "runs": runs}
    elif a.kind == "s10B":     # T2 (pre-registered LR) + Stage-11 screening at the T2 budget (probe-selected LRs)
        runs = [run("M1", r, "T2", s, "B", 1000, lr_frame=LR_FRAME, tag="v1lr")]
        runs += [run(f, r, "T2", s, "B", 1000, lrc) for f in a.fams.split(",") if f]
        cfg = {"job": f"s10B-r{r}-s{s}", "streams": B, "runs": runs}
    elif a.kind == "s10C":     # T3 budget: M1 at the pre-registered LR + optional families at probe-selected LRs
        runs = [run("M1", r, "T3", s, "B", 4000, lr_frame=LR_FRAME, tag="v1lr")]
        runs += [run(f, r, "T3", s, "B", 4000, lrc) for f in a.long.split(",") if f]
        cfg = {"job": f"s10C-r{r}-s{s}", "streams": B, "runs": runs}
    elif a.kind == "s11":
        runs = [run(f, r, "T2", s, "B", 1000, lrc) for f in a.fams.split(",") if f]
        cfg = {"job": f"s11-r{r}-s{s}", "streams": B, "runs": runs}
    else:
        raise ValueError(a.kind)
    cfg.update({"es_set": "es2", "eval_every": 50, "patience": 8, "group": a.group})
    path = OUT / f"{cfg['job']}.json"
    path.write_text(json.dumps(cfg, indent=1) + "\n")
    print(path, [x["name"] for x in cfg["runs"]])


if __name__ == "__main__":
    main()
