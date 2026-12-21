"""Pilot v5 correctness audit, GPU part (PILOT_V5_PLAN.md §7). Real configuration (d = 512, 6 layers, T = 4), B300.

1. bf16 identities at real size: every R kind at initialisation = A4 (forward bitwise); R3 with a = M, c = 1 − M,
   bimodal ε = 0 (anchor and residual) and O100 (carry and anchor) = S256 (forward bitwise); compile ≡ eager.
2. Reproduction: the v5 code evaluates reused v3 / v4 checkpoints (100M, 1B, 3B) and must reproduce the NLL recorded
   during their training (same evaluation set, same batch shape).
3. Random-mask models on GPU: per-step masks on the right device, deterministic, 4-mask evaluation.
4. Calibration of HE-cal (PLAN §4): per-boundary mean of ‖M ⊙ δ‖ / ‖δ‖, δ = y − x, measured on stat5 with the S256
   checkpoint of the same training scale (100M: v4 screen S256-s0; 1B: v4 s23 S256-s0).
5. Smoke training through the real training loop (40 steps) for one model of every v5 kind: finite loss, interface
   parameters move, throughput.
Writes results/pilot_v5/audit/gpu_audit.json and results/pilot_v5/audit/he_calibration.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from looprank.pretrain.data import EvalSet  # noqa: E402
from looprank.pretrain.model import ArchConfig, LMConfig, LoopLM, split_mask  # noqa: E402
from looprank.pretrain.train import RES5, RunConfig, evaluate, train  # noqa: E402
from v5_make_runs import ARCH, COMMON, SCALE  # noqa: E402

OUT = RES5 / "audit"
OUT.mkdir(parents=True, exist_ok=True)
CK = {"v3": ROOT / "cache" / "pilot_v3" / "ckpt", "v4": ROOT / "cache" / "pilot_v4" / "ckpt"}
RS = {"v3": ROOT / "results" / "pilot_v3", "v4": ROOT / "results" / "pilot_v4"}
dev = "cuda"
lm = LMConfig()
res = {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "checks": {}}


def chk(name, ok, **info):
    res["checks"][name] = {"ok": bool(ok), **info}
    print(("PASS " if ok else "FAIL ") + name, json.dumps(info, default=float), flush=True)


def build(arch, seed=0):
    return LoopLM(lm, ArchConfig(**arch), seed=seed).to(dev)


def fwd(m, x):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        return m(x)[0].float()


def load(pv, stage, name, tag="final"):
    sd = torch.load(CK[pv] / stage / name / f"{tag}.pt", map_location="cpu", weights_only=False)
    m = LoopLM(LMConfig(**sd["cfg"]["lm"]), ArchConfig(**sd["cfg"]["arch"]), seed=sd["cfg"]["seed"])
    m.load_state_dict(sd["model"])
    return m.to(dev).eval(), sd


def main():
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev5 = EvalSet("dev5")
    x = dev5.X[:8].to(dev)
    # ------------------------------------------------------------------ 1. identities at real size (bf16)
    a4 = build(ARCH["A4"]).eval()
    s256 = build(ARCH["S256"]).eval()
    la4, ls = fwd(a4, x), fwd(s256, x)
    for n in ("R1-0.1", "R2", "R3", "R5", "R6r", "R6n", "R6c", "R7s2", "R7c2", "R7c1"):
        m = build(ARCH[n]).eval()
        if n == "R1-0.1":      # a fixed α ≠ 0 is not A4 at init; check it differs
            chk(f"init_{n}_differs_from_A4", not torch.equal(fwd(m, x), la4))
            continue
        chk(f"init_{n}_equals_A4_bf16", torch.equal(fwd(m, x), la4))
    M = split_mask(512, 256, "last").to(dev)
    r3 = build(ARCH["R3"]).eval()
    with torch.no_grad():
        r3.inj_a.copy_(M.float())
        r3.inj_c.copy_(1.0 - M.float())
    chk("R3_at_M_equals_S256_bf16", torch.equal(fwd(r3, x), ls))
    for n, arch in (("bimodal0_anchor", {"kind": "H", "loops": 4, "gate_kind": "bimodal", "mix": "anchor", "g": 0.0}),
                    ("bimodal0_residual", {"kind": "H", "loops": 4, "gate_kind": "bimodal", "mix": "residual", "g": 0.0}),
                    ("O100_carry", {"kind": "O", "loops": 4, "rho": 1.0}),
                    ("O100_anchor", {"kind": "O", "loops": 4, "rho": 1.0, "reset": "anchor"})):
        chk(f"{n}_equals_S256_bf16", torch.equal(fwd(build(arch).eval(), x), ls))
    for n in ("R3", "R5", "R7c2", "HA-lc", "HE-tok", "O0", "RM-step"):
        m = build(ARCH[n]).eval()
        with torch.no_grad():
            for pn, p in m.named_parameters():
                if not pn.startswith(("emb.", "stack.")):
                    p.add_(0.05 * torch.randn_like(p))
        e = fwd(m, x)
        m.stack_fn = torch.compile(m.stack, dynamic=False)
        c = fwd(m, x)
        r = float((e - c).norm() / e.norm())
        chk(f"compile_equals_eager_{n}", r < 2e-2, rel_logits=r)
    # ------------------------------------------------------------------ 2. reproduction of reused checkpoints
    reuse = [("v3", "screen", "A4-s0", "dev3"), ("v4", "screen", "S256-s0", "dev3"), ("v3", "s18", "A4-s0", "dev3"),
             ("v4", "s23", "S256-s0", "dev3"), ("v4", "s24", "S256-s3", "dev4"), ("v4", "s24", "A4-s3", "dev4")]
    sets = {}
    for pv, stage, name, sname in reuse:
        m, sd = load(pv, stage, name)
        m.stack_fn = torch.compile(m.stack, dynamic=False)
        es = sets.setdefault(sname, EvalSet(sname))
        r = evaluate(m, es, bs=64, device=dev)
        rec = [json.loads(l) for l in (RS[pv] / stage / name / "evals.jsonl").read_text().splitlines()]
        want = [q for q in rec if q.get("tag") == "final"][-1][f"{sname}_nll"]
        chk(f"reproduce_{pv}_{stage}_{name}_{sname}", abs(r["nll"] - want) < 2e-5, recomputed=r["nll"], recorded=want,
            diff=r["nll"] - want)
        del m
    # ------------------------------------------------------------------ 3. random masks on GPU
    m = build(ARCH["RM-indep"])
    m.train()
    m.set_train_step(5)
    m1, m2 = m._masks_v5()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        l1 = m(x, torch.roll(x, -1, 1))[0]
    m.set_train_step(5)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        l2 = m(x, torch.roll(x, -1, 1))[0]
    chk("random_mask_device_and_determinism", m1.device.type == "cuda" and torch.equal(l1, l2) and not torch.equal(m1, m2),
        loss=float(l1))
    m.eval()
    r = evaluate(m, EvalSet("dev5", max_docs=20), bs=16, device=dev)
    chk("random_mask_4mask_eval", len(r["nll_per_mask"]) == 4 and abs(np.mean(r["nll_per_mask"]) - r["nll"]) < 1e-9,
        per_mask=r["nll_per_mask"])
    # ------------------------------------------------------------------ 4. HE calibration on stat5
    stat5 = EvalSet("stat5")
    xs = stat5.X[:128].to(dev)
    cal = {}
    for key, (pv, stage, name) in {"screen": ("v4", "screen", "S256-s0"), "train1b": ("v4", "s23", "S256-s0")}.items():
        m, _ = load(pv, stage, name)
        Md = split_mask(512, 256, "last").to(dev).float()
        acc = {1: [], 2: []}

        def hook(t, xn, info):
            d = (info["y"].float() - info["x_prev"].float())
            acc[t].append(((d * Md).norm(dim=-1) / (d.norm(dim=-1) + 1e-6)).flatten().cpu())
            return xn
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(xs), 32):
                m(xs[i:i + 32], bhook=hook)
        a = [float(torch.cat(acc[t]).mean()) for t in (1, 2)]
        sd_ = [float(torch.cat(acc[t]).std()) for t in (1, 2)]
        cal[key] = {"alpha_per_boundary": a, "std_per_boundary": sd_, "ckpt": f"{pv}:{stage}/{name}/final.pt",
                    "set": "stat5", "n_windows": len(xs), "n_positions": int(torch.cat(acc[1]).numel())}
        print("calibration", key, cal[key], flush=True)
        del m
    (OUT / "he_calibration.json").write_text(json.dumps(cal, indent=1))
    # ------------------------------------------------------------------ 5. smoke training, every v5 kind
    smoke = {}
    for n in ("R3", "R5", "R7c2", "R6n", "HA-lc", "HR-ls", "HE-tok", "HA-rp", "O0", "O50a", "RM-step", "RM-cyc4"):
        cfg = RunConfig(**{**COMMON, **SCALE["screen"], "seed": 0, "lr": 1e-3, "arch": ARCH[n], "name": f"smoke-{n}",
                           "stage": "audit_smoke", "max_steps_this_job": 40, "eval_sets": ["dev5"],
                           "compile": False, "log_every": 10})
        s = train(cfg, log=lambda q: None)
        log = [json.loads(l) for l in (RES5 / "audit_smoke" / f"smoke-{n}" / "log.jsonl").read_text().splitlines()]
        smoke[n] = {"status": s["status"], "loss_first": log[0]["loss"], "loss_last": log[-1]["loss"],
                    "tokens_per_s_train": s["tokens_per_s_train"], "params": s["params"]["total"],
                    "flops_train": s["flops"]["train"]}
        chk(f"smoke_{n}", np.isfinite(log[-1]["loss"]) and log[-1]["loss"] < log[0]["loss"], **smoke[n])
    res["smoke"] = smoke
    res["elapsed_s"] = time.time() - t0
    res["all_ok"] = all(v["ok"] for v in res["checks"].values())
    (OUT / "gpu_audit.json").write_text(json.dumps(res, indent=1, default=float))
    print("ALL OK" if res["all_ok"] else "SOME CHECKS FAILED", f"{res['elapsed_s']:.0f}s")


if __name__ == "__main__":
    main()
