"""Stage 17 chain for one A4 run (one GPU allocation): P1 (PCA), P2 LR check + P2 (learned, frozen backbone),
PCA at the 75 % stable checkpoint and P5 (late bottleneck, joint continuation). PILOT_V3_PLAN.md §9.

    scripts/v3_stage17.py --stage screen --a4 A4-s0 --r 64 [--skip-lrcheck-lr 1e-3] [--no-p5]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looprank.pretrain.train import CK3, RES3, RunConfig, train  # noqa: E402

PY = sys.executable


def run(args):
    print("+", " ".join(args), flush=True)
    subprocess.run([PY, *args], check=True, cwd=ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="screen")
    ap.add_argument("--a4", required=True)
    ap.add_argument("--r", type=int, default=64)
    ap.add_argument("--p2-lr", type=float, default=None, help="skip the LR check and use this LR")
    ap.add_argument("--p2-steps", type=int, default=1536)
    ap.add_argument("--lrcheck-steps", type=int, default=300)
    ap.add_argument("--no-p5", action="store_true")
    ap.add_argument("--only-p5", action="store_true")
    ap.add_argument("--eval-sets", default="dev3")
    a = ap.parse_args()
    seed = a.a4.split("-s")[-1]
    ck = CK3 / a.stage / a.a4
    final = ck / "final.pt"
    tag = f"r{a.r}-s{seed}"
    if not a.only_p5:
        run(["scripts/v3_posthoc.py", "pca", "--ckpt", str(final), "--r", str(a.r), "--name", f"P1-{tag}", "--stage", a.stage,
             "--eval-sets", a.eval_sets])
        lr = a.p2_lr
        if lr is None:
            run(["scripts/v3_posthoc.py", "lrcheck", "--ckpt", str(final), "--r", str(a.r), "--name", f"P2lr-{tag}",
                 "--stage", a.stage, "--steps", str(a.lrcheck_steps)])
            lr = json.loads((RES3 / a.stage / f"P2lr-{tag}" / "summary.json").read_text())["best_lr"]
        run(["scripts/v3_posthoc.py", "learned", "--ckpt", str(final), "--r", str(a.r), "--name", f"P2-{tag}", "--stage",
             a.stage, "--lr", str(lr), "--steps", str(a.p2_steps), "--eval-sets", a.eval_sets])
    if a.no_p5:
        return
    a4cfg = json.loads((RES3 / a.stage / a.a4 / "config.json").read_text())
    tok_ck = sorted(ck.glob("tok*M.pt"))
    assert len(tok_ck) == 1, tok_ck
    run(["scripts/v3_posthoc.py", "pca", "--ckpt", str(tok_ck[0]), "--r", str(a.r), "--name", f"P1-{tag}-{tok_ck[0].stem}",
         "--stage", a.stage, "--eval-sets", a.eval_sets])
    upath = CK3 / a.stage / f"U_pca_r{a.r}_{a.a4}_{tok_ck[0].stem}.npy"
    import torch
    resume_step = int(torch.load(tok_ck[0], map_location="cpu", weights_only=False)["step"])
    cfg = dict(a4cfg)
    cfg.update(name=f"P5-B{a.r}-s{seed}", arch={"kind": "B", "loops": 4, "r": a.r}, init_from=str(tok_ck[0]),
               init_U=str(upath), resume_step=resume_step, save_tokens_m=[], eval_tokens_m=[])
    (RES3 / a.stage / cfg["name"]).mkdir(parents=True, exist_ok=True)
    train(RunConfig(**cfg), log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
