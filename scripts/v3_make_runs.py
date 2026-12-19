"""Generate Pilot v3 run configs (configs/pilot_v3/runs/<stage>/<name>.json). Login-node safe: writes JSON only.

    scripts/v3_make_runs.py smoke
    scripts/v3_make_runs.py lrsweep
    scripts/v3_make_runs.py screen --lr 1e-3 [--compile]
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs" / "pilot_v3" / "runs"

# name -> ArchConfig kwargs
ARCH = {
    "A2": dict(kind="A", loops=2), "A3": dict(kind="A", loops=3), "A4": dict(kind="A", loops=4),
    **{f"B{r}": dict(kind="B", loops=4, r=r) for r in (8, 16, 32, 64, 128, 256)},
    **{f"C{r}": dict(kind="C", loops=4, r=r, gate="token") for r in (16, 32, 64, 128)},
    "C64const": dict(kind="C", loops=4, r=64, gate="const"), "C64scale": dict(kind="C", loops=4, r=64, gate="scale"),
    **{f"D{r}": dict(kind="B", loops=4, r=r, fixed_U=True) for r in (32, 64, 128)},
    "D1-64": dict(kind="D1", loops=4, r=64), "D2-64": dict(kind="D2", loops=4, r=64),
}


def base(**kw):
    c = dict(stage="screen", lm={}, seed=0, lr=1e-3, steps=1536, batch_seqs=128, warmup=100, decay_frac=0.2, wd=0.1,
             betas=[0.9, 0.95], clip=1.0, eval_tokens_m=[5, 10, 25, 50, 75], save_tokens_m=[], compile=False,
             eval_sets=["dev3"], eval_bs=64, log_every=25)
    c.update(kw)
    return c


def write(stage, name, cfg):
    p = OUT / stage / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    cfg = dict(cfg, name=name, stage=stage)
    p.write_text(json.dumps(cfg, indent=1))
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1536)
    ap.add_argument("--archs", default=None)
    ap.add_argument("--stage", default=None)
    ap.add_argument("--save-tokens", default="")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--no-p5-save", action="store_true")
    a = ap.parse_args()
    out = []
    if a.what == "smoke":
        for comp in (False, True):
            for n in ("A4", "B64", "C64"):
                nm = f"{n}-{'compile' if comp else 'eager'}"
                out.append(write("smoke", nm, base(arch=ARCH[n], compile=comp, max_steps_this_job=40, profile_steps=10,
                                                   eval_tokens_m=[], log_every=5, seed=0, lr=6e-4)))
    elif a.what == "lrsweep":
        for n in ("A4", "B64"):
            for lr in (3e-4, 6e-4, 1e-3, 2e-3):
                out.append(write("lrsweep", f"{n}-lr{lr:g}", base(arch=ARCH[n], lr=lr, steps=768, seed=100, compile=a.compile,
                                                                 eval_tokens_m=[5, 10, 25])))
    elif a.what in ("lrsweep_extra",):
        for n in ("A4", "B64"):
            out.append(write("lrsweep", f"{n}-lr{a.lr:g}", base(arch=ARCH[n], lr=a.lr, steps=768, seed=100, compile=a.compile,
                                                               eval_tokens_m=[5, 10, 25])))
    elif a.what == "runs":
        stage = a.stage or "screen"
        save = [float(x) for x in a.save_tokens.split(",") if x]
        for n in a.archs.split(","):
            nm = f"{n}-s{a.seed}"
            out.append(write(stage, nm, base(arch=ARCH[n], lr=a.lr, steps=a.steps, seed=a.seed, compile=a.compile,
                                             save_tokens_m=save if n == "A4" else [])))
    elif a.what == "s18":
        # Stage 18 (R1): 1B tokens = 15,360 steps; A3-FM = 19,417 steps (equal training FLOPs to A4)
        ev = [50, 100, 200, 300, 500, 750]
        for n in a.archs.split(","):
            arch_key, steps, evn = n, 15360, ev
            if n == "A3-FM":
                arch_key, steps, evn = "A3", 19417, ev + [1000]
            save = [11520 * 65536 / 1e6] if n == "A4" and not a.no_p5_save else []      # 75 % stable checkpoint for P5
            out.append(write("s18", f"{n}{a.suffix}-s{a.seed}", base(arch=ARCH[arch_key], lr=a.lr, steps=steps, seed=a.seed,
                                                            compile=True, eval_tokens_m=evn, save_tokens_m=save,
                                                            log_every=50)))
    else:
        raise SystemExit(f"unknown {a.what}")
    for p in out:
        print(p.relative_to(ROOT))


if __name__ == "__main__":
    main()
