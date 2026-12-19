"""Pilot v3 correctness audit, GPU part (PILOT_V3_PLAN.md §5): real configuration, bf16 autocast, SDPA backend,
torch.compile equivalence, overfit sanity (S), checkpoint/resume through the real training loop (O), finiteness (T).
Writes results/pilot_v3/audit/gpu_audit.json.
"""
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from looprank.pretrain.model import ArchConfig, LMConfig, LoopLM  # noqa: E402
from looprank.pretrain.train import RES3, RunConfig, backbone_fingerprint, lr_at, make_optimizer, train  # noqa: E402

OUT = RES3 / "audit"
OUT.mkdir(parents=True, exist_ok=True)
dev = "cuda"
lm = LMConfig()
res = {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "checks": {}}


def chk(name, ok, **info):
    res["checks"][name] = {"ok": bool(ok), **info}
    print(("PASS " if ok else "FAIL ") + name, json.dumps(info), flush=True)


def main_checks():
    global ARCHS
    ARCHS = {"A2": ArchConfig("A", 2), "A3": ArchConfig("A", 3), "A4": ArchConfig("A", 4),
             "B64": ArchConfig("B", 4, r=64), "C64": ArchConfig("C", 4, r=64, gate="token"),
             "C64const": ArchConfig("C", 4, r=64, gate="const"), "C64scale": ArchConfig("C", 4, r=64, gate="scale"),
             "D64": ArchConfig("B", 4, r=64, fixed_U=True), "D1-64": ArchConfig("D1", 4, r=64), "D2-64": ArchConfig("D2", 4, r=64),
             "B0": ArchConfig("B", 4, r=0), "B512id": ArchConfig("B", 4, r=512, identity_U=True)}
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, lm.vocab, (8, 512), generator=g).to(dev)
    y = torch.roll(x, -1, 1)
    models = {n: LoopLM(lm, a, seed=0).to(dev) for n, a in ARCHS.items()}
    fps = {n: backbone_fingerprint(m) for n, m in models.items()}
    chk("init_backbone_identical_across_archs", len(set(fps.values())) == 1, fp=list(fps.values())[0][:16])

    # SDPA backend actually used for bf16 causal attention (flash expected)
    from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402
    chk("cudnn_sdp_disabled", not torch.backends.cuda.cudnn_sdp_enabled())
    q = torch.randn(8, 8, 512, 64, device=dev, dtype=torch.bfloat16)
    try:
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
        chk("sdpa_flash_available", True)
    except Exception as e:  # noqa: BLE001
        chk("sdpa_flash_available", False, err=str(e)[:200])

    logits = {}
    for n, m in models.items():
        m.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, lg, _ = m(x, y)
        loss.backward()
        gfin = all(torch.isfinite(p.grad).all().item() for p in m.parameters() if p.grad is not None)
        logits[n] = lg.detach().float()
        chk(f"fwd_bwd_finite_{n}", torch.isfinite(loss).item() and gfin, loss=float(loss))
    chk("bf16_B512identity_equals_A4", torch.equal(logits["B512id"], logits["A4"]),
        maxdiff=float((logits["B512id"] - logits["A4"]).abs().max()))
    chk("bf16_B0_equals_A2", torch.equal(logits["B0"], logits["A2"]), maxdiff=float((logits["B0"] - logits["A2"]).abs().max()))
    ga = {k: p.grad.clone() for k, p in models["A2"].named_parameters() if k.startswith(("emb.", "stack."))}
    gb = {k: p.grad.clone() for k, p in models["B0"].named_parameters() if k.startswith(("emb.", "stack."))}
    # GPU noise floor: the same A2 backward twice (flash-attention backward is not bitwise deterministic)
    models["A2"].zero_grad()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        l2, _, _ = models["A2"](x, y)
    l2.backward()
    ga2 = {k: p.grad.clone() for k, p in models["A2"].named_parameters() if k.startswith(("emb.", "stack."))}
    rel = lambda u, v: float(torch.sqrt(sum(((u[k] - v[k]).float() ** 2).sum() for k in u) / sum((u[k].float() ** 2).sum() for k in u)))  # noqa: E731
    floor, diff = rel(ga, ga2), rel(ga, gb)
    chk("bf16_B0_grad_equals_A2_within_rerun_noise", diff <= max(3 * floor, 1e-6), rel_diff=diff, rerun_noise_floor=floor,
        bitwise=all(torch.equal(ga[k], gb[k]) for k in ga))
    chk("D64_U_has_no_grad", models["D64"].U_raw.grad is None)
    chk("B64_U_grad_nonzero", models["B64"].U_raw.grad.abs().max().item() > 0)

    # torch.compile equivalence (compile only the shared stack)
    for n in ("A4", "B64", "C64"):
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
        rel = float((out.float() - ref.float()).norm() / ref.float().norm())
        chk(f"compile_matches_eager_{n}", rel < 2e-2, rel_l2=rel, compile_s=tc)

    # S: overfit a fixed small batch with the real configuration
    xo = torch.randint(0, lm.vocab, (4, 129), generator=g).to(dev)
    for n in ("A4", "B64", "C64"):
        m = LoopLM(lm, ARCHS[n], seed=1).to(dev)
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



RESUME_ONLY = '--resume-only' in sys.argv
if RESUME_ONLY:
    prev = OUT / 'gpu_audit.json'
    if prev.exists():
        res['checks'] = json.loads(prev.read_text())['checks']
else:
    main_checks()

# O: checkpoint / resume through the real training loop (needs train3 + dev3)
try:
    base = dict(stage="audit", lm=asdict(lm), arch=asdict(ArchConfig("C", 4, r=64, gate="token")), seed=0, lr=6e-4, steps=40, batch_seqs=16,
                warmup=5, decay_frac=0.25, eval_tokens_m=(), save_tokens_m=(0.16384,), eval_sets=("dev3",), log_every=1)
    full = train(RunConfig(name="resume_full", **base))
    ck = ROOT / "cache" / "pilot_v3" / "ckpt" / "audit" / "resume_full" / "tok0.16384M.pt"
    part = train(RunConfig(name="resume_part", init_from=str(ck), resume_step=20, **base))
    lf = [json.loads(l) for l in open(RES3 / "audit" / "resume_full" / "log.jsonl")]
    lp = [json.loads(l) for l in open(RES3 / "audit" / "resume_part" / "log.jsonl")]
    a = {r["step"]: r["loss"] for r in lf}
    b = {r["step"]: r["loss"] for r in lp}
    common = sorted(set(a) & set(b))
    md = max(abs(a[s] - b[s]) for s in common)
    fa = json.loads((RES3 / "audit" / "resume_full" / "evals.jsonl").read_text().splitlines()[-1])["dev3_nll"]
    fb = json.loads((RES3 / "audit" / "resume_part" / "evals.jsonl").read_text().splitlines()[-1])["dev3_nll"]
    chk("resume_matches_uninterrupted", md < 1e-2 and abs(fa - fb) < 1e-2, steps=common[:3] + common[-2:],
        max_loss_diff=md, final_dev_nll=[fa, fb])
except Exception as e:  # noqa: BLE001
    import traceback
    traceback.print_exc()
    chk("resume_matches_uninterrupted", False, err=str(e)[:300])

res["n_fail"] = sum(not v["ok"] for v in res["checks"].values())
(OUT / "gpu_audit.json").write_text(json.dumps(res, indent=1))
print("FAILED CHECKS:", [k for k, v in res["checks"].items() if not v["ok"]])
