"""Pilot v4 correctness audit, GPU part (PILOT_V4_PLAN.md §2 Stage 21 and §3.1). Real configuration, B300.

Part S  (channel split): init identity across architectures, fwd/bwd finiteness, bf16 S512 ≡ A4 and S0 ≡ A2 (forward
        bitwise, gradients within the flash-backward rerun noise), static/dynamic channel bookkeeping in bf16,
        compile ≡ eager, overfit sanity, checkpoint/resume through the real training loop.
Part B  (Stage 21, B ≡ Bu on the v3 checkpoints B16/B64/B256 seed 0, 1B tokens): per-loop hidden states, logits, NLL,
        KL, top-1 agreement, backbone and U_raw gradients, error growth across boundaries, orthogonality error, in FP64,
        FP32 (TF32 off) and BF16 autocast; full dev3 NLL with both implementations (and reproduction of the v3
        training-time dev3 values, which also checks that the v4 code reproduces v3 checkpoints); forward / training
        step time and peak memory of B256 vs Bu256 (compiled stack).
Writes results/pilot_v4/audit/gpu_audit.json.
"""
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from looprank.pretrain.analysis4 import stiefel_tangent  # noqa: E402
from looprank.pretrain.data import EvalSet  # noqa: E402
from looprank.pretrain.model import ArchConfig, LMConfig, LoopLM  # noqa: E402
from looprank.pretrain.train import RES3, RES4, RunConfig, backbone_fingerprint, evaluate, lr_at, make_optimizer, train  # noqa: E402

OUT = RES4 / "audit"
OUT.mkdir(parents=True, exist_ok=True)
CK3 = ROOT / "cache" / "pilot_v3" / "ckpt"
dev = "cuda"
lm = LMConfig()
res = {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "checks": {}, "equivalence": {}}


def chk(name, ok, **info):
    res["checks"][name] = {"ok": bool(ok), **info}
    print(("PASS " if ok else "FAIL ") + name, json.dumps(info, default=float), flush=True)


def rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / a.norm().clamp_min(1e-300))


def grel(ga, gb):
    num = sum(((ga[k].double() - gb[k].double()) ** 2).sum() for k in ga)
    den = sum((ga[k].double() ** 2).sum() for k in ga)
    return float(torch.sqrt(num / den))


# ============================================================================================== Part S
def part_s():
    A = {"A2": ArchConfig("A", 2), "A4": ArchConfig("A", 4), "S0": ArchConfig("S", 4, r=0), "S512": ArchConfig("S", 4, r=512),
         "S256": ArchConfig("S", 4, r=256), "S256-first": ArchConfig("S", 4, r=256, split="first"),
         "S256-perm": ArchConfig("S", 4, r=256, split="perm"), "S128": ArchConfig("S", 4, r=128),
         "B256": ArchConfig("B", 4, r=256), "Bu256": ArchConfig("Bu", 4, r=256), "D256": ArchConfig("B", 4, r=256, fixed_U=True),
         "D2c-256": ArchConfig("D2c", 4, r=256), "D2-256": ArchConfig("D2", 4, r=256), "D1-256": ArchConfig("D1", 4, r=256)}
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, lm.vocab, (8, 512), generator=g).to(dev)
    y = torch.roll(x, -1, 1)
    models = {n: LoopLM(lm, a, seed=0).to(dev) for n, a in A.items()}
    fps = {n: backbone_fingerprint(m) for n, m in models.items()}
    chk("init_backbone_identical_across_archs", len(set(fps.values())) == 1, fp=list(fps.values())[0][:16],
        matches_v3_seed0="0da21c9267fb912a" == list(fps.values())[0][:16])
    chk("cudnn_sdp_disabled", not torch.backends.cuda.cudnn_sdp_enabled())
    logits, grads = {}, {}
    for n, m in models.items():
        m.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, lg, _ = m(x, y)
        loss.backward()
        gfin = all(torch.isfinite(p.grad).all().item() for p in m.parameters() if p.grad is not None)
        logits[n] = lg.detach().float()
        grads[n] = {k: p.grad.clone() for k, p in m.named_parameters() if k.startswith(("emb.", "stack."))}
        chk(f"fwd_bwd_finite_{n}", torch.isfinite(loss).item() and gfin, loss=float(loss))
    chk("bf16_S512_forward_equals_A4_bitwise", torch.equal(logits["S512"], logits["A4"]),
        maxdiff=float((logits["S512"] - logits["A4"]).abs().max()))
    chk("bf16_S0_forward_equals_A2_bitwise", torch.equal(logits["S0"], logits["A2"]),
        maxdiff=float((logits["S0"] - logits["A2"]).abs().max()))
    # rerun noise floor of the flash backward
    for ref, other in (("A2", "S0"), ("A4", "S512")):
        m = models[ref]
        m.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l2, _, _ = m(x, y)
        l2.backward()
        g2 = {k: p.grad.clone() for k, p in m.named_parameters() if k.startswith(("emb.", "stack."))}
        floor, diff = grel(grads[ref], g2), grel(grads[ref], grads[other])
        chk(f"bf16_{other}_grad_equals_{ref}_within_rerun_noise", diff <= max(3 * floor, 1e-6), rel_diff=diff,
            rerun_noise_floor=floor, bitwise=all(torch.equal(grads[ref][k], grads[other][k]) for k in g2))
    # static / dynamic bookkeeping in bf16 (trace of the real model)
    for n in ("S256", "S256-perm", "S128"):
        m = models[n]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, tr = m(x, trace=True)
        st = ~m.dyn_mask
        ok = (torch.equal(tr["x1"][..., st], tr["h1"][..., st]) and torch.equal(tr["x2"][..., st], tr["h1"][..., st])
              and torch.equal(tr["x1"][..., ~st], tr["h2"][..., ~st]) and torch.equal(tr["x2"][..., ~st], tr["h3"][..., ~st]))
        chk(f"bf16_{n}_static_kept_dynamic_from_output", ok,
            static_block_update_rel=float((tr["h3"][..., st] - tr["x2"][..., st]).norm() / tr["x2"][..., st].norm()))
    chk("S_has_no_extra_parameters", sum(p.numel() for p in models["S256"].parameters()) ==
        sum(p.numel() for p in models["A4"].parameters()), n=sum(p.numel() for p in models["S256"].parameters()))
    # compile equivalence (only the shared stack is compiled, as in v3)
    for n in ("A4", "S256", "Bu256", "D2c-256"):
        m = models[n]
        m.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ref, _ = m(x)
            t0 = time.time()
            m.stack_fn = torch.compile(m.stack, dynamic=False)
            out, _ = m(x)
            tc = time.time() - t0
        m.stack_fn = m.stack
        m.train()
        r_ = float((out.float() - ref.float()).norm() / ref.float().norm())
        chk(f"compile_matches_eager_{n}", r_ < 2e-2, rel_l2=r_, compile_s=tc)
    del models
    torch.cuda.empty_cache()
    # overfit
    xo = torch.randint(0, lm.vocab, (4, 129), generator=g).to(dev)
    for n in ("S256", "D2c-256"):
        m = LoopLM(lm, A[n], seed=1).to(dev)
        rc = RunConfig(name="ovf", lr=1e-3, steps=300, warmup=20, decay_frac=0.0, wd=0.0)
        opt = make_optimizer(m, rc)
        for s in range(300):
            for gg in opt.param_groups:
                gg["lr"] = lr_at(s, rc)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _, _ = m(xo[:, :-1], xo[:, 1:])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            m.retract_()
        chk(f"overfit_{n}", loss.item() < 0.5, final_loss=float(loss))
    # resume through the real training loop (v4 results / checkpoint roots)
    try:
        base = dict(stage="audit", pilot="v4", lm=asdict(lm), arch=asdict(A["S256"]), seed=0, lr=6e-4, steps=40, batch_seqs=16,
                    warmup=5, decay_frac=0.25, eval_tokens_m=(), save_tokens_m=(0.16384,), eval_sets=("dev3",), log_every=1)
        train(RunConfig(name="resume_full", **base))
        ck = ROOT / "cache" / "pilot_v4" / "ckpt" / "audit" / "resume_full" / "tok0.16384M.pt"
        train(RunConfig(name="resume_part", init_from=str(ck), resume_step=20, **base))
        lf = [json.loads(l) for l in open(RES4 / "audit" / "resume_full" / "log.jsonl")]
        lp = [json.loads(l) for l in open(RES4 / "audit" / "resume_part" / "log.jsonl")]
        a = {r["step"]: r["loss"] for r in lf}
        b = {r["step"]: r["loss"] for r in lp}
        common = sorted(set(a) & set(b))
        md = max(abs(a[s] - b[s]) for s in common)
        fa = json.loads((RES4 / "audit" / "resume_full" / "evals.jsonl").read_text().splitlines()[-1])["dev3_nll"]
        fb = json.loads((RES4 / "audit" / "resume_part" / "evals.jsonl").read_text().splitlines()[-1])["dev3_nll"]
        chk("resume_matches_uninterrupted_S256", md < 1e-2 and abs(fa - fb) < 1e-2, steps=common[:2] + common[-2:],
            max_loss_diff=md, final_dev_nll=[fa, fb], has_clip_frac="clip_frac" in lf[-1])
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        chk("resume_matches_uninterrupted_S256", False, err=str(e)[:300])


# ============================================================================================== Part B (Stage 21)
def load(name, kind, r):
    sd = torch.load(CK3 / "s18" / name / "final.pt", map_location="cpu", weights_only=False)
    m = LoopLM(lm, ArchConfig(kind, 4, r=r), seed=0)
    m.load_state_dict(sd["model"])
    return m


def run(m, x, y, prec):
    """forward (trace) + backward in a given precision. Returns dict of tensors (fp64 copies)."""
    m.zero_grad(set_to_none=True)
    if prec == "bf16":
        ctx = torch.autocast("cuda", dtype=torch.bfloat16)
    else:
        ctx = torch.autocast("cuda", enabled=False)
    with ctx:
        h, tr = m.hidden(x, trace=True, bhook=lambda t, s, info: s)        # v4 path for both B and Bu (trace has x1, x2)
        lg = m.logits(h)
    lgf = lg.double() if prec == "fp64" else lg.float()
    loss = Fn.cross_entropy(lgf.reshape(-1, lgf.shape[-1]), y.reshape(-1))
    loss.backward()
    out = {k: v.detach().double() for k, v in tr.items()}
    out["logits"] = lg.detach().double()
    out["logp"] = torch.log_softmax(lg.detach().double(), -1)
    out["nll"] = float(loss)
    out["grads"] = {k: p.grad.detach().double().clone() for k, p in m.named_parameters() if k.startswith(("emb.", "stack."))}
    out["gU"] = m.U_raw.grad.detach().double().clone()
    return out


def compare(a, b):
    o = {}
    for k in ("h1", "h2", "x1", "h3", "x2", "h4"):
        o[f"{k}_rel_l2"] = rel(a[k], b[k])
        o[f"{k}_max_abs"] = float((a[k] - b[k]).abs().max())
    o["logits_rel_l2"] = rel(a["logits"], b["logits"])
    o["dnll"] = b["nll"] - a["nll"]
    pa = a["logp"].exp()
    o["kl_mean"] = float((pa * (a["logp"] - b["logp"])).sum(-1).mean())
    o["top1_agree"] = float((a["logits"].argmax(-1) == b["logits"].argmax(-1)).double().mean())
    o["grad_backbone_rel"] = grel(a["grads"], b["grads"])
    o["grad_U_rel"] = rel(a["gU"], b["gU"])
    return o


def part_b():
    ev3 = EvalSet("dev3")
    xb, yb = ev3.X[:16].to(dev), ev3.Y[:16].to(dev)
    yb = torch.where(yb < 0, torch.zeros_like(yb), yb)          # 16 full windows; no padding expected in the first rows
    recorded = {}
    for n in ("B16-s0", "B64-s0", "B256-s0", "A4-s0", "A3-FM-s0"):
        recorded[n] = json.loads((RES3 / "s18" / n / "evals.jsonl").read_text().splitlines()[-1])["dev3_nll"]
    for r in (16, 64, 256):
        name = f"B{r}-s0"
        E = {}
        for prec in ("fp64", "fp32", "bf16"):
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            mb, mu = load(name, "B", r), load(name, "Bu", r)
            if prec == "fp64":
                mb, mu = mb.double(), mu.double()
            mb, mu = mb.to(dev), mu.to(dev)
            xs = xb if prec != "fp64" else xb[:4]
            ys = yb if prec != "fp64" else yb[:4]
            a1 = run(mb, xs, ys, prec)
            a2 = run(mb, xs, ys, prec)              # rerun of the same implementation (noise floor)
            b1 = run(mu, xs, ys, prec)
            U = mb.U().detach()
            e = {"B_vs_Bu": compare(a1, b1), "B_vs_B_rerun": compare(a1, a2),
                 "orth_err_fro": float((U.t() @ U - torch.eye(r, device=dev, dtype=U.dtype)).norm()),
                 "batch": f"{xs.shape[0]}x{xs.shape[1]} dev3 windows"}
            E[prec] = e
            del mb, mu, a1, a2, b1
            torch.cuda.empty_cache()
        # Euclidean dL/dU (free leaf, no QR) vs Stiefel-tangent component, fp64
        out = {}
        U0 = None
        for kind in ("B", "Bu"):
            m = load(name, kind, r).double().to(dev)
            U0 = m.U().detach() if U0 is None else U0
            leaf = U0.clone().requires_grad_(True)
            m.U = lambda leaf=leaf: leaf
            h, _ = m.hidden(xb[:4], bhook=lambda t, s, info: s)
            lg = m.logits(h)
            Fn.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb[:4].reshape(-1)).backward()
            out[kind] = leaf.grad.detach().clone()
            del m
        E["fp64_U_free_leaf"] = {"euclidean_grad_rel_diff": rel(out["B"], out["Bu"]),
                                 "tangent_grad_rel_diff": rel(stiefel_tangent(U0, out["B"]), stiefel_tangent(U0, out["Bu"]))}
        # full dev3 NLL, bf16, both implementations (+ v3 recorded value)
        torch.backends.cuda.matmul.allow_tf32 = True
        for kind in ("B", "Bu"):
            m = load(name, kind, r).to(dev)
            m.stack_fn = torch.compile(m.stack, dynamic=False)
            E.setdefault("dev3_full_bf16", {})[kind] = evaluate(m, ev3, bs=64)["nll"]
            del m
        E["dev3_full_bf16"]["v3_recorded"] = recorded[name]
        res["equivalence"][name] = E
        print(name, json.dumps(E, indent=1, default=float), flush=True)
        t = E
        chk(f"A_fp64_{name}", t["fp64"]["B_vs_Bu"]["logits_rel_l2"] < 1e-10 and abs(t["fp64"]["B_vs_Bu"]["dnll"]) < 1e-10
            and t["fp64"]["B_vs_Bu"]["grad_backbone_rel"] < 1e-8 and t["fp64"]["B_vs_Bu"]["grad_U_rel"] < 1e-8,
            **{k: t["fp64"]["B_vs_Bu"][k] for k in ("logits_rel_l2", "dnll", "grad_backbone_rel", "grad_U_rel")})
        f32 = t["fp32"]["B_vs_Bu"]
        chk(f"A_fp32_{name}", f32["logits_rel_l2"] < 1e-4 and abs(f32["dnll"]) < 1e-5 and f32["kl_mean"] < 1e-6
            and f32["grad_backbone_rel"] <= max(3 * t["fp32"]["B_vs_B_rerun"]["grad_backbone_rel"], 1e-3),
            **{k: f32[k] for k in ("logits_rel_l2", "dnll", "kl_mean", "grad_backbone_rel", "grad_U_rel")},
            rerun_grad=t["fp32"]["B_vs_B_rerun"]["grad_backbone_rel"])
        b16 = t["bf16"]["B_vs_Bu"]
        dfull = abs(t["dev3_full_bf16"]["Bu"] - t["dev3_full_bf16"]["B"])
        chk(f"A_bf16_{name}", abs(b16["dnll"]) < 2e-3 and b16["kl_mean"] < 1e-3 and b16["top1_agree"] > 0.99 and dfull < 1e-3,
            **{k: b16[k] for k in ("logits_rel_l2", "dnll", "kl_mean", "top1_agree", "grad_backbone_rel", "grad_U_rel")},
            rerun_grad=t["bf16"]["B_vs_B_rerun"]["grad_backbone_rel"], dev3_full_abs_diff=dfull)
        chk(f"v4_code_reproduces_v3_dev3_{name}", abs(t["dev3_full_bf16"]["B"] - recorded[name]) < 2e-4,
            v4=t["dev3_full_bf16"]["B"], v3=recorded[name])
    for n in ("A4-s0", "A3-FM-s0"):
        sd = torch.load(CK3 / "s18" / n / "final.pt", map_location="cpu", weights_only=False)
        m = LoopLM(lm, ArchConfig(**sd["cfg"]["arch"]), seed=0)
        m.load_state_dict(sd["model"])
        m = m.to(dev)
        m.stack_fn = torch.compile(m.stack, dynamic=False)
        v = evaluate(m, ev3, bs=64)["nll"]
        chk(f"v4_code_reproduces_v3_dev3_{n}", abs(v - recorded[n]) < 2e-4, v4=v, v3=recorded[n])
        del m
    # speed / memory, B256 vs Bu256 (compiled stack, bf16), interleaved repeats
    torch.backends.cuda.matmul.allow_tf32 = True
    g = torch.Generator().manual_seed(1)
    xf = torch.randint(0, lm.vocab, (64, 512), generator=g).to(dev)
    xt = torch.randint(0, lm.vocab, (128, 513), generator=g).to(dev)
    perf = {}
    ms = {k: load("B256-s0", k, 256).to(dev) for k in ("B", "Bu")}
    for m in ms.values():
        m.stack_fn = torch.compile(m.stack, dynamic=False)
    opts = {k: make_optimizer(m, RunConfig(name="p")) for k, m in ms.items()}
    for rep in range(3):
        for k, m in ms.items():
            m.eval()
            torch.cuda.reset_peak_memory_stats()
            ts = []
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for i in range(12):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    m(xf)
                    torch.cuda.synchronize()
                    ts.append(time.perf_counter() - t0)
            perf.setdefault(k, {}).setdefault("fwd_ms_bs64", []).append(1000 * float(np.median(ts[2:])))
            perf[k].setdefault("fwd_peak_gb", []).append(torch.cuda.max_memory_allocated() / 2**30)
            m.train()
            torch.cuda.reset_peak_memory_stats()
            ts = []
            for i in range(8):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, _, _ = m(xt[:, :-1], xt[:, 1:])
                loss.backward()
                opts[k].zero_grad(set_to_none=True)          # no optimizer step: weights unchanged across repeats
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
            perf[k].setdefault("fwd_bwd_ms_bs128", []).append(1000 * float(np.median(ts[2:])))
            perf[k].setdefault("train_peak_gb", []).append(torch.cuda.max_memory_allocated() / 2**30)
    res["equivalence"]["perf_B256_vs_Bu256"] = perf
    print("perf", json.dumps(perf, indent=1), flush=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["s", "b"]
    if "s" in which:
        part_s()
    if "b" in which:
        part_b()
    res["n_fail"] = sum(not v["ok"] for v in res["checks"].values())
    (OUT / f"gpu_audit{'' if which == ['s', 'b'] else '_' + '_'.join(which)}.json").write_text(json.dumps(res, indent=1, default=float))
    print("FAILED CHECKS:", [k for k, v in res["checks"].items() if not v["ok"]])
