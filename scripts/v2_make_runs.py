"""Write Pilot v2 training-job configs (configs/v2_runs/*.json). Pure config generation (no computation).

  python3 scripts/v2_make_runs.py <job-kind> [options]     (prints the files written)

Kinds:
  s10A  --r R --seed S [--steps 1000,4000]           M1 T0 (and T1) on v1 wt_calib_big
  s10B  --r R --seed S --lrc FAM=LR,... [--long M3,M2d]  M1 T2 + T3 on train2, Stage-11 interfaces at the T2 budget,
                                                     optional interfaces also at the T3 budget
  s11   --r R --seed S --lrc ... [--fams M1,M2g,M2d,M3a,M3] [--steps 1000] [--init pca]
Run names: <family>-r<r>-<budget>-s<seed>[-<init>] with budget T0..T3.
"""
import argparse
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "configs" / "v2_runs"
LR_FRAME = 1e-2


def run(fam, r, budget, seed, stream, steps, lrc, init="pca", tag=""):
    nm = f"{fam}-r{r}-{budget}-s{seed}{('-' + tag) if tag else ''}"
    d = {"name": nm, "family": fam, "r": r, "init": init, "stream": stream, "max_steps": steps, "lr_frame": LR_FRAME}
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
    ap.add_argument("--fams", default="M2g,M2d,M3a,M3")
    ap.add_argument("--t0-only", action="store_true")
    ap.add_argument("--group", type=int, default=4)
    a = ap.parse_args()
    lrc = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in a.lrc.split(",") if kv}
    r, s = a.r, a.seed
    if a.kind == "s10A":
        runs = [run("M1", r, "T0", s, "A", 1000, lrc)]
        if not a.t0_only:
            runs.append(run("M1", r, "T1", s, "A", 4000, lrc))
        cfg = {"job": f"s10A-r{r}-s{s}", "streams": [{"key": "A", "dataset": "wt_calib_big", "seed": s, "bs": 8}], "runs": runs}
    elif a.kind == "s10B":
        runs = [run("M1", r, "T2", s, "B", 1000, lrc), run("M1", r, "T3", s, "B", 4000, lrc)]
        runs += [run(f, r, "T2", s, "B", 1000, lrc) for f in a.fams.split(",") if f]
        runs += [run(f, r, "T3", s, "B", 4000, lrc) for f in a.long.split(",") if f]
        cfg = {"job": f"s10B-r{r}-s{s}", "streams": [{"key": "B", "dataset": "train2", "seed": s, "bs": 8}], "runs": runs}
    elif a.kind == "s11":
        runs = [run(f, r, "T2", s, "B", 1000, lrc) for f in a.fams.split(",") if f]
        cfg = {"job": f"s11-r{r}-s{s}", "streams": [{"key": "B", "dataset": "train2", "seed": s, "bs": 8}], "runs": runs}
    else:
        raise ValueError(a.kind)
    cfg.update({"es_set": "es2", "eval_every": 50, "patience": 8, "group": a.group})
    path = OUT / f"{cfg['job']}.json"
    path.write_text(json.dumps(cfg, indent=1) + "\n")
    print(path, [x["name"] for x in cfg["runs"]])


if __name__ == "__main__":
    main()
