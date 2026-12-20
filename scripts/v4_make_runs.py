"""Generate Pilot v4 run configs (configs/pilot_v4/runs/<stage>/<name>.json). Login-node safe: writes JSON only.

    scripts/v4_make_runs.py screen                      # Stage 22: 100M tokens, seed 0, v3 protocol (train3, stream tag 3)
    scripts/v4_make_runs.py s23 --archs S256,D256 --seed 0     # Stage 23: 1B tokens, v3 protocol
    scripts/v4_make_runs.py s24 --archs A4,S256,B256,A3-FM --seed 3 --fm-match S256   # Stage 24: 3B tokens, train4

The Stage 22/23 configs reproduce the v3 protocol exactly (same data stream and order, same init, same schedule, same
lr, compile) so that v3 runs can be reused as strictly paired baselines. Stage 24 uses train4 with a new window order.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs" / "pilot_v4" / "runs"

ARCH = {
    "A2": dict(kind="A", loops=2), "A3": dict(kind="A", loops=3), "A4": dict(kind="A", loops=4),
    **{f"B{r}": dict(kind="B", loops=4, r=r) for r in (16, 32, 64, 128, 256)},
    **{f"D{r}": dict(kind="B", loops=4, r=r, fixed_U=True) for r in (64, 256)},
    **{f"S{r}": dict(kind="S", loops=4, r=r) for r in (16, 32, 64, 128, 192, 256, 320, 384, 448)},
    "S256-first": dict(kind="S", loops=4, r=256, split="first"),
    "S256-interleave": dict(kind="S", loops=4, r=256, split="interleave"),
    "Bu256": dict(kind="Bu", loops=4, r=256),
    "D1-256": dict(kind="D1", loops=4, r=256), "D2-256": dict(kind="D2", loops=4, r=256),
    "D2c-64": dict(kind="D2c", loops=4, r=64), "D2c-256": dict(kind="D2c", loops=4, r=256),
}

# Stage 22 new runs (PILOT_V4_PLAN.md §3.2). Reused from v3 screening (same protocol): A2 A3 A4 B16 B32 B64 B128 B256
# C* D64 D1-64 D2-64.
SCREEN_NEW = ["S16", "S32", "S64", "S128", "S192", "S256", "S320", "S384", "S448", "D256", "D2c-64", "D2c-256",
              "D1-256", "D2-256", "S256-first", "S256-interleave", "Bu256", "B256"]

# training FLOPs per token (flops.py; 3 x forward + amortised QR), used for the A3-FM step counts
TRAIN_FLOPS = {"A4": 598_548_480, "S256": 598_548_480, "A3": 473_487_360, "B256": 601_698_304 + 268_435_456 / 65_536}
STEPS_3B = 45_776                      # 45,776 x 65,536 = 2,999,975,936 tokens


def base(**kw):
    c = dict(lm={}, seed=0, lr=1e-3, steps=1536, batch_seqs=128, warmup=100, decay_frac=0.2, wd=0.1,
             betas=[0.9, 0.95], clip=1.0, eval_tokens_m=[5, 10, 25, 50, 75], save_tokens_m=[], compile=True,
             eval_sets=["dev4", "dev3"], eval_bs=64, log_every=25, pilot="v4", train_data="train3", stream_tag=3,
             save_model_tokens_m=[], stable_end_opt=False, eval_in_decay=False)
    c.update(kw)
    return c


def write(stage, name, cfg):
    p = OUT / stage / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    cfg = dict(cfg, name=name, stage=stage)
    p.write_text(json.dumps(cfg, indent=1))
    return p


def fm_steps(match):
    """A3 steps whose training FLOPs equal STEPS_3B steps of ``match`` (nearest integer)."""
    return int(round(STEPS_3B * TRAIN_FLOPS[match] / TRAIN_FLOPS["A3"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("--archs", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fm-match", default="S256")
    ap.add_argument("--name-suffix", default="")
    ap.add_argument("--eval-sets", default=None, help="comma list; default dev4,dev3")
    a = ap.parse_args()
    out = []
    ev_sets = a.eval_sets.split(",") if a.eval_sets else ["dev4", "dev3"]
    if a.what == "screen":
        for n in (a.archs.split(",") if a.archs else SCREEN_NEW):
            out.append(write("screen", f"{n}{a.name_suffix}-s0", base(arch=ARCH[n], seed=0, eval_sets=ev_sets)))
    elif a.what == "s23":
        for n in a.archs.split(","):
            out.append(write("s23", f"{n}-s{a.seed}", base(arch=ARCH[n], seed=a.seed, steps=15360, log_every=50, eval_sets=ev_sets,
                                                         eval_tokens_m=[50, 100, 200, 300, 500, 750])))
    elif a.what == "s24":
        ev = [100, 250, 500, 750, 1000, 1500, 2000, 2500]
        for n in a.archs.split(","):
            if n == "A3-FM":
                key, steps, evn, nm = "A3", fm_steps(a.fm_match), ev + [3000, 3500], ("A3-FM" if a.fm_match == "S256" else f"A3-FM-{a.fm_match}")
            else:
                key, steps, evn, nm = n, STEPS_3B, ev, n
            out.append(write("s24", f"{nm}-s{a.seed}", base(arch=ARCH[key], seed=a.seed, steps=steps, log_every=50,
                                                           eval_tokens_m=evn, eval_sets=["dev4", "dev3"], train_data="train4",
                                                           stream_tag=4, save_model_tokens_m=[1000], eval_in_decay=True)))
    else:
        raise SystemExit(f"unknown {a.what}")
    for p in out:
        print(p.relative_to(ROOT))


if __name__ == "__main__":
    main()
