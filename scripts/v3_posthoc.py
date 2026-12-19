"""Pilot v3 Stage 17: post-hoc compression of a trained A4 (PILOT_V3_PLAN.md §9).

    pca      P1: second moment of the natural dynamic states v = h_{t+1} − h_1 (boundaries 1, 2 pooled) of the frozen
                 A4 on stat3; U = top-r eigenvectors; inserted with the B closed-loop structure; backbone frozen.
                 Also writes U to cache (init for P2 and for P5).
    learned  P2: frozen A4 backbone, only U (QR-parametrised, init = P1) trained with KL(p_A4 || p_compressed) on the
                 A4's own training stream (seed of the A4 run), Adam, warmup 50, cosine to 10 %.
    lrcheck  P2 learning-rate check: short runs, dev3 KL.

    scripts/v3_posthoc.py pca --ckpt <A4 final.pt> --r 64 --name P1-r64-s0 --stage screen
    scripts/v3_posthoc.py learned --ckpt ... --r 64 --lr 1e-3 --steps 1536 --name P2-r64-s0 --stage screen
"""
import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from looprank.pretrain.data import EvalSet, TrainStream  # noqa: E402
from looprank.pretrain.model import ArchConfig, LMConfig, LoopLM  # noqa: E402
from looprank.pretrain.train import CK3, RES3, evaluate  # noqa: E402

dev = "cuda"


def load_a4(ckpt):
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = sd["cfg"]
    lm = LMConfig(**cfg["lm"])
    arch = ArchConfig(**cfg["arch"])
    assert arch.kind == "A" and arch.loops == 4
    m = LoopLM(lm, arch, seed=cfg["seed"]).to(dev)
    m.load_state_dict(sd["model"])
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    m.stack_fn = torch.compile(m.stack, dynamic=False)
    return m, cfg, sd


def compressed_from(a4: LoopLM, cfg, r, U):
    m = LoopLM(a4.cfg, ArchConfig("B", 4, r=r), seed=cfg["seed"], U_init=U).to(dev)
    missing, unexpected = m.load_state_dict(a4.state_dict(), strict=False)
    assert missing == ["U_raw"] and not unexpected, (missing, unexpected)
    for n, p in m.named_parameters():
        p.requires_grad_(n == "U_raw")
    m.stack_fn = torch.compile(m.stack, dynamic=False)
    return m


@torch.no_grad()
def pca_basis(a4, r, es: EvalSet, bs=64):
    d = a4.cfg.d
    M = torch.zeros(d, d, dtype=torch.float64, device=dev)
    n = 0
    for s, k, x, y in es.batches(bs):
        x, y = x.to(dev), y.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, tr = a4(x, trace=True)
        valid = (y[:k] >= 0)
        b = tr["h1"][:k].float()
        for t in (2, 3):
            v = (tr[f"h{t}"][:k].float() - b)[valid].double()
            M += v.t() @ v
            n += v.shape[0]
    M /= n
    evals, evecs = torch.linalg.eigh(M)
    order = torch.argsort(evals, descending=True)
    evals, evecs = evals[order], evecs[:, order]
    U = evecs[:, :r].float().cpu().numpy()
    frac = float(evals[:r].sum() / evals.sum())
    return U, {"energy_frac_top_r": frac, "n_vectors": n, "eig_top10": evals[:10].cpu().tolist(),
               "eig_sum": float(evals.sum())}


@torch.no_grad()
def kl_eval(teacher, student, es: EvalSet, bs=64):
    tot, n = 0.0, 0
    for s, k, x, y in es.batches(bs):
        x, y = x.to(dev), y.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lt, _ = teacher(x)
            ls, _ = student(x)
        valid = y >= 0
        lpt = torch.log_softmax(lt.float(), -1)
        lps = torch.log_softmax(ls.float(), -1)
        kl = (lpt.exp() * (lpt - lps)).sum(-1)
        tot += float(kl[valid].sum())
        n += int(valid.sum())
    return tot / n


def train_U(teacher, student, cfg_a4, lr, steps, batch_seqs=128, warmup=50, log=print, es=None, eval_every=0):
    stream = TrainStream(seed=cfg_a4["seed"], batch_seqs=batch_seqs)
    opt = torch.optim.Adam([student.U_raw], lr=lr)
    hist = []
    t0 = time.time()
    student.train()
    for step in range(steps):
        lr_t = lr * (step + 1) / warmup if step < warmup else lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
        for g in opt.param_groups:
            g["lr"] = lr_t
        x, _ = stream.batch(step, dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lt, _ = teacher(x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ls, _ = student(x)
        lpt = torch.log_softmax(lt.float(), -1)
        lps = torch.log_softmax(ls.float(), -1)
        loss = (lpt.exp() * (lpt - lps)).sum(-1).mean()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        student.retract_()
        if (step + 1) % 25 == 0 or step + 1 == steps:
            rec = {"step": step + 1, "kl_train": float(loss), "lr": lr_t, "s": time.time() - t0}
            if es is not None and eval_every and ((step + 1) % eval_every == 0 or step + 1 == steps):
                student.eval()
                rec["kl_dev3"] = kl_eval(teacher, student, es)
                student.train()
            hist.append(rec)
            log(json.dumps(rec))
    student.eval()
    return hist, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pca", "learned", "lrcheck"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--r", type=int, default=64)
    ap.add_argument("--name", required=True)
    ap.add_argument("--stage", default="screen")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lrs", default="3e-4,1e-3,3e-3")
    ap.add_argument("--steps", type=int, default=1536)
    ap.add_argument("--calib", default="stat3")
    ap.add_argument("--eval-sets", default="dev3")
    args = ap.parse_args()
    out = RES3 / args.stage / args.name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    a4, cfg, _ = load_a4(args.ckpt)
    upath = CK3 / args.stage / f"U_pca_r{args.r}_{Path(args.ckpt).parent.name}_{Path(args.ckpt).stem}.npy"
    upath.parent.mkdir(parents=True, exist_ok=True)
    if upath.exists():
        U = np.load(upath)
        pinfo = json.loads(upath.with_suffix(".json").read_text())
    else:
        U, pinfo = pca_basis(a4, args.r, EvalSet(args.calib))
        np.save(upath, U)
        upath.with_suffix(".json").write_text(json.dumps(pinfo))
    summ = {"mode": args.mode, "ckpt": args.ckpt, "r": args.r, "a4_cfg_name": cfg["name"], "pca": pinfo,
            "U_pca_path": str(upath), "teacher_forwards_tokens": 0, "iface_train_tokens": 0}
    evs = {n: EvalSet(n) for n in args.eval_sets.split(",")}
    if args.mode == "lrcheck":
        res = {}
        for lr in [float(v) for v in args.lrs.split(",")]:
            st = compressed_from(a4, cfg, args.r, U)
            hist, dt = train_U(a4, st, cfg, lr, args.steps, es=evs["dev3"], eval_every=args.steps)
            res[f"{lr:g}"] = {"kl_dev3": hist[-1]["kl_dev3"], "s": dt}
        best = min(res, key=lambda k: res[k]["kl_dev3"])
        summ.update({"lrcheck": res, "best_lr": float(best), "steps": args.steps})
    else:
        st = compressed_from(a4, cfg, args.r, U)
        if args.mode == "learned":
            hist, dt = train_U(a4, st, cfg, args.lr, args.steps, es=evs.get("dev3"), eval_every=256)
            summ.update({"lr": args.lr, "steps": args.steps, "train_s": dt, "hist": hist,
                         "iface_train_tokens": args.steps * 128 * 512, "teacher_forwards_tokens": args.steps * 128 * 512})
            torch.save({"U_raw": st.U_raw.detach().cpu(), "ckpt": args.ckpt, "r": args.r}, CK3 / args.stage / f"{args.name}_U.pt")
        for n, es in evs.items():
            r = evaluate(st, es, device=dev)
            np.savez(out / f"perdoc_{n}_final.npz", nll_doc=r["nll_doc"], ntok_doc=r["ntok_doc"], top1_doc=r["top1_doc"])
            summ[f"{n}_nll"] = r["nll"]
            summ[f"{n}_kl"] = kl_eval(a4, st, es)
    summ["wall_s"] = time.time() - t0
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "hist"}, indent=1))


if __name__ == "__main__":
    main()
