"""Stage 26 efficiency benchmark (GPU, PILOT_V4_PLAN.md §8). One job, one GPU, one software stack, same implementation
for every architecture (the training implementation: compiled shared stack F, eager boundary).

Architectures: A4, A3, B256 (anchor form, as trained), Bu256 (update form), D256 (fixed Haar U), S256 (coordinate split,
torch.cat), S256-where (same split through torch.where; implementation check only).

Measured (warmup, cuda synchronize, R interleaved rounds with a fresh random architecture order per round; per round the
median of n repeats; reported: median over rounds and [min, max] range over rounds):
  - training step (fwd + bwd + clip + AdamW + retract) at batch 128 x 512: tokens/s, peak memory
  - teacher-forced forward: bs1 latency, bs8 latency, bs64 and bs256 throughput, peak inference memory
  - autoregressive decode with a per-(loop, layer) KV cache (eager, all archs identical code): prefill 128, then 128
    greedy steps at bs1 and bs32; cached decode logits are checked against the full forward
  - boundary micro-costs: the boundary op alone (cat / where / projection) and U = QR(Ũ) forward+backward
  - torch.profiler breakdown of one training step (op categories)
  - graph breaks of the compiled stack (dynamo counters); optional whole-model compile (forward only, every arch)
Persistent state: analytic (what must be kept per token across loops / across decode steps).
Teacher-forced throughput is NOT decode speed; S256 still runs four full loops (no static-channel skipping).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looprank.pretrain.flops import flops_per_token, param_counts  # noqa: E402
from looprank.pretrain.model import ArchConfig, LMConfig, LoopLM, apply_rope  # noqa: E402
from looprank.pretrain.train import RES4, RunConfig, make_optimizer  # noqa: E402

dev = "cuda"
ARCHS = {"A4": ArchConfig("A", 4), "A3": ArchConfig("A", 3), "B256": ArchConfig("B", 4, r=256),
         "Bu256": ArchConfig("Bu", 4, r=256), "D256": ArchConfig("B", 4, r=256, fixed_U=True),
         "S256": ArchConfig("S", 4, r=256), "S256-where": ArchConfig("S", 4, r=256, split="interleave")}


def sync_time(fn, n):
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def build(name, compile_=True):
    m = LoopLM(LMConfig(), ARCHS[name], seed=0).to(dev)
    if compile_:
        m.stack_fn = torch.compile(m.stack, dynamic=False)
    return m


# ------------------------------------------------------------------------------------------------ KV-cache decoding
class Cached:
    """Per-(loop, layer) KV cache decoding for LoopLM (eager). Position-wise boundaries make this exact."""

    def __init__(self, m: LoopLM, B, maxlen, dtype=torch.bfloat16):
        c = m.cfg
        self.m, self.B = m, B
        T = m.arch.loops
        self.K = torch.zeros(T, c.n_layers, B, c.n_heads, maxlen, c.head_dim, device=dev, dtype=dtype)
        self.V = torch.zeros_like(self.K)
        self.U = m.U().detach() if m.U_raw is not None and m.arch.r > 0 else None

    def F(self, x, loop, p0):
        m = self.m
        c = m.cfg
        B, n, d = x.shape
        H, hd = c.n_heads, c.head_dim
        cos, sin = m.cos[p0:p0 + n], m.sin[p0:p0 + n]
        for li, blk in enumerate(m.stack.blocks):
            q, k, v = blk.qkv(blk.n1(x)).view(B, n, 3, H, hd).permute(2, 0, 3, 1, 4)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            self.K[loop, li, :, :, p0:p0 + n] = k
            self.V[loop, li, :, :, p0:p0 + n] = v
            kk, vv = self.K[loop, li, :, :, :p0 + n], self.V[loop, li, :, :, :p0 + n]
            a = Fn.scaled_dot_product_attention(q.contiguous(), kk, vv, is_causal=(n > 1 and p0 == 0))
            x = x + blk.o(a.transpose(1, 2).reshape(B, n, d))
            g, u = blk.gu(blk.n2(x)).chunk(2, -1)
            x = x + blk.down(Fn.silu(g) * u)
        return m.stack.norm(x)

    def step(self, ids, p0):
        """Logits for positions p0 .. p0 + n − 1 given the cache for positions < p0."""
        m = self.m
        a = m.arch
        e = m.emb(ids)
        if a.kind == "A":
            h = e
            for t in range(a.loops):
                h = self.F(h, t, p0)
            return m.logits(h)
        b = self.F(e, 0, p0)
        x = b
        for t in range(1, a.loops):
            y = self.F(x, t, p0)
            if t == a.loops - 1:
                return m.logits(y)
            x = m.boundary(x, y, b, self.U)


@torch.no_grad()
def decode(m, B, prefill=128, steps=128, check=False):
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, m.cfg.vocab, (B, prefill), generator=g).to(dev)
    out = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        cache = Cached(m, B, prefill + steps)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lg = cache.step(ids, 0)
        torch.cuda.synchronize()
        out["prefill_ms"] = 1000 * (time.perf_counter() - t0)
        nxt = lg[:, -1:].argmax(-1)
        seq = [ids, nxt]
        t0 = time.perf_counter()
        for s in range(steps - 1):
            lg = cache.step(nxt, prefill + s)
            nxt = lg[:, -1:].argmax(-1)
            seq.append(nxt)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        out["decode_ms_per_step"] = 1000 * dt / (steps - 1)
        out["decode_tokens_per_s"] = B * (steps - 1) / dt
        out["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
        out["kv_cache_gb"] = 2 * cache.K.numel() * 2 / 2**30
        if check:                                    # cached logits of the last step vs the full forward of the sequence
            full = torch.cat(seq, 1)[:, :-1]
            lf, _ = m(full)
            ref = lf[:, -1].float()
            out["check_rel_diff_last_logits"] = float((lg[:, -1].float() - ref).norm() / ref.norm())
            out["check_top1_agree"] = float((lg[:, -1].argmax(-1) == ref.argmax(-1)).float().mean())
    return out


@torch.no_grad()
def decode_exact_fp32(m, B=2, prefill=16, steps=8):
    """fp32, no autocast: teacher-forced cached decoding (prefill, then one token per step) vs the model's own eager
    full forward on the same ids. Isolates cache / reimplementation errors from bf16 rounding."""
    g = torch.Generator().manual_seed(2)
    ids = torch.randint(0, m.cfg.vocab, (B, prefill + steps), generator=g).to(dev)
    sf = m.stack_fn
    m.stack_fn = m.stack                             # eager reference
    try:
        lf, _ = m(ids)
    finally:
        m.stack_fn = sf
    cache = Cached(m, B, prefill + steps, dtype=torch.float32)
    outs = [cache.step(ids[:, :prefill], 0)]
    for s in range(steps):
        outs.append(cache.step(ids[:, prefill + s:prefill + s + 1], prefill + s))
    lc = torch.cat(outs, 1)
    lf = lf[:, :lc.shape[1]]
    return {"max_rel_diff_fp32": float(((lc - lf).norm(dim=-1) / lf.norm(dim=-1)).max()),
            "top1_agree_fp32": float((lc.argmax(-1) == lf.argmax(-1)).float().mean()),
            "positions_checked": int(lc.shape[1])}


def event_breakdown(m, opt, Xtr, reps=5):
    """CUDA-event timing of one training step's parts (fallback when CUPTI / torch.profiler has no device events):
    forward split into shared-block calls F, boundary ops, U = QR(Ũ) and the rest (embedding, logits, loss);
    backward, clip, optimizer, retraction as wholes. Median over reps (after one warm rep), in ms."""
    m.train()
    ev = []

    def wrap(fn, key):
        def w(*args, **kw):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            out = fn(*args, **kw)
            e.record()
            ev.append((key, s, e))
            return out
        return w
    keys = ("F", "boundary", "U")
    for k in keys:
        object.__setattr__(m, k, wrap(getattr(m, k), {"F": "block_F", "boundary": "boundary", "U": "U_qr"}[k]))
    acc = {}
    try:
        for i in range(reps + 1):
            ev.clear()
            E = {k: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                 for k in ("step", "fwd", "bwd", "clip", "opt", "retract")}
            E["step"][0].record()
            E["fwd"][0].record()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _, _ = m(Xtr[:, :-1], Xtr[:, 1:])
            E["fwd"][1].record()
            E["bwd"][0].record()
            loss.backward()
            E["bwd"][1].record()
            E["clip"][0].record()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            E["clip"][1].record()
            E["opt"][0].record()
            opt.step()
            opt.zero_grad(set_to_none=True)
            E["opt"][1].record()
            E["retract"][0].record()
            m.retract_()
            E["retract"][1].record()
            E["step"][1].record()
            torch.cuda.synchronize()
            if i == 0:
                continue
            rec = {k: s.elapsed_time(e) for k, (s, e) in E.items()}
            for key, s, e in ev:
                rec["fwd_" + key] = rec.get("fwd_" + key, 0.0) + s.elapsed_time(e)
            rec["n_F_calls"], rec["n_boundary_calls"] = sum(k == "block_F" for k, _, _ in ev), sum(k == "boundary" for k, _, _ in ev)
            rec["fwd_other"] = rec["fwd"] - sum(rec.get("fwd_" + k, 0.0) for k in ("block_F", "boundary", "U_qr"))
            for k, v in rec.items():
                acc.setdefault(k, []).append(v)
    finally:
        for k in keys:
            m.__dict__.pop(k, None)
    return {k: float(np.median(v)) for k, v in acc.items()}


# ------------------------------------------------------------------------------------------------ profiler categories
CATS = [("attention", ("flash", "fmha", "attention", "sdpa")),
        ("qr", ("geqr", "orgqr", "ormqr", "larf", "cusolver", "householder", "qr_")),
        ("cat_where_copy", ("catarraybatched", "copy_kernel", "where", "direct_copy")),
        ("matmul", ("gemm", "nvjet", "xmma", "cutlass", "cublas", "sm100", "sm90")),
        ("optimizer", ("adam", "multi_tensor", "foreach")), ("compiled_triton", ("triton_",))]


def profile_step(step):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        step()
        torch.cuda.synchronize()
    from torch.autograd import DeviceType
    rows = []
    for e in prof.key_averages():
        if getattr(e, "device_type", None) != DeviceType.CUDA:      # device kernels only (no double counting)
            continue
        t = getattr(e, "self_device_time_total", None)
        if t is None:
            t = getattr(e, "self_cuda_time_total", 0)
        if t and t > 0:
            rows.append((e.key, float(t)))
    tot = sum(t for _, t in rows)
    if tot == 0:
        return {"error": "no CUDA device events recorded (CUPTI unavailable on this device/driver); see event_breakdown"}
    cats = {c: 0.0 for c, _ in CATS}
    cats["other"] = 0.0
    for k, t in rows:
        kl = k.lower()
        for c, pats in CATS:
            if any(p in kl for p in pats):
                cats[c] += t
                break
        else:
            cats["other"] += t
    top = sorted(rows, key=lambda r: -r[1])[:15]
    return {"total_device_ms": tot / 1000, "share": {c: v / tot for c, v in cats.items()},
            "top15": [(k[:90], t / 1000) for k, t in top]}


def state_sizes(name, lm=LMConfig()):
    a = ARCHS[name]
    d, T, L = lm.d, a.loops, lm.n_layers
    kv = T * L * 2 * d
    if a.kind == "A":
        live = d
        note = "current state x only"
    elif a.kind == "S":
        live = d
        note = "x only: static coordinates are part of x (d − r kept, r refreshed)"
    elif a.kind == "Bu":
        live = d
        note = "x only (update form); U (d x r) shared across tokens"
    else:
        live = 2 * d
        note = "implementation keeps b (d) and x (d); mathematically b + its r-dim projection suffice (d + r)"
    return {"between_loop_values_per_token_impl": live, "note": note, "kv_cache_values_per_token": kv,
            "kv_cache_bytes_per_token_bf16": 2 * kv}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--full-compile", action="store_true")
    ap.add_argument("--out", default="analysis/efficiency.json")
    a = ap.parse_args()
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 64
    names = list(ARCHS)
    lm = LMConfig()
    out = {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "rounds": a.rounds, "archs": {},
           "note": "median over rounds of per-round medians; range = [min, max] over rounds; interleaved order. "
                   "*_peak_gb includes every resident model + optimizer (same offset for all archs); "
                   "*_peak_above_resident_gb is the step's own transient memory (activations, grads, workspaces)."}
    models, opts = {}, {}
    g = torch.Generator().manual_seed(0)
    X = {bs: torch.randint(0, lm.vocab, (bs, 512), generator=g).to(dev) for bs in (1, 8, 64, 256)}
    Xtr = torch.randint(0, lm.vocab, (128, 513), generator=g).to(dev)
    from torch._dynamo.utils import counters
    for n in names:
        counters.clear()
        m = build(n)
        models[n] = m
        opts[n] = make_optimizer(m, RunConfig(name="bench"))
        t0 = time.perf_counter()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            m(X[8])
        torch.cuda.synchronize()
        rec = {"params": param_counts(lm, ARCHS[n]), "flops": flops_per_token(lm, ARCHS[n]), "state": state_sizes(n),
               "first_call_compile_s": time.perf_counter() - t0}
        rec["graph_breaks"] = int(sum(counters["graph_break"].values()))
        rec["graph_break_reasons"] = {k[:120]: v for k, v in counters["graph_break"].items()}
        rec["unique_graphs"] = int(counters["stats"].get("unique_graphs", 0))
        out["archs"][n] = rec

    def train_step(n):
        m, opt = models[n], opts[n]
        m.train()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _, _ = m(Xtr[:, :-1], Xtr[:, 1:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        m.retract_()

    def fwd(n, bs):
        m = models[n]
        m.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            m(X[bs])

    for n in names:                                  # warmup (compile for every shape)
        for _ in range(3):
            train_step(n)
        for bs in X:
            for _ in range(2):
                fwd(n, bs)
    torch.cuda.synchronize()
    meas = {n: {} for n in names}
    rng = np.random.default_rng(0)
    for rd in range(a.rounds):
        order = [names[i] for i in rng.permutation(len(names))]
        for n in order:
            r = meas[n]
            torch.cuda.synchronize()
            resident = torch.cuda.memory_allocated()     # all 7 models + optimizer states stay resident
            torch.cuda.reset_peak_memory_stats()
            dt = sync_time(lambda: train_step(n), 10)
            r.setdefault("train_tokens_per_s", []).append(128 * 512 / dt)
            r.setdefault("train_peak_gb", []).append(torch.cuda.max_memory_allocated() / 2**30)
            r.setdefault("train_peak_above_resident_gb", []).append((torch.cuda.max_memory_allocated() - resident) / 2**30)
            for bs, reps in ((1, 50), (8, 30), (64, 15), (256, 6)):
                torch.cuda.synchronize()
                resident = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                dt = sync_time(lambda: fwd(n, bs), reps)
                r.setdefault(f"fwd_bs{bs}_ms", []).append(1000 * dt)
                r.setdefault(f"fwd_bs{bs}_tokens_per_s", []).append(bs * 512 / dt)
                r.setdefault(f"fwd_bs{bs}_peak_gb", []).append(torch.cuda.max_memory_allocated() / 2**30)
                r.setdefault(f"fwd_bs{bs}_peak_above_resident_gb", []).append((torch.cuda.max_memory_allocated() - resident) / 2**30)
        print(f"round {rd} done", flush=True)
    for n in names:
        out["archs"][n]["timing"] = {k: {"median": float(np.median(v)), "range": [float(min(v)), float(max(v))], "per_round": v}
                                     for k, v in meas[n].items()}
    # boundary micro-costs (fp32 interface as in training; bs 128 x 512)
    for n in names:
        m = models[n]
        x = torch.randn(128, 512, lm.d, device=dev, dtype=torch.float32)
        y, b = torch.randn_like(x), torch.randn_like(x)
        U = m.U().detach() if m.U_raw is not None else None
        out["archs"][n]["boundary_op_ms"] = 1000 * sync_time(lambda: m.boundary(x, y, b, U), 30)
        if m.U_raw is not None and m.U_raw.requires_grad:
            def qr():
                Uq = m.U()
                Uq.sum().backward()
                m.U_raw.grad = None
            out["archs"][n]["qr_fwd_bwd_ms"] = 1000 * sync_time(qr, 30)
    # CUDA-event breakdown and fp32 decode exactness (do not need CUPTI)
    for n in names:
        out["archs"][n]["event_breakdown_train_step_ms"] = event_breakdown(models[n], opts[n], Xtr)
        out["archs"][n]["decode_exact_fp32"] = decode_exact_fp32(models[n])
        print(n, "breakdown", json.dumps({k: round(v, 3) for k, v in out["archs"][n]["event_breakdown_train_step_ms"].items()}),
              "fp32-decode", json.dumps(out["archs"][n]["decode_exact_fp32"]), flush=True)
    # profiler (one training step each, after warmup; needs CUPTI device events)
    for n in names:
        try:
            out["archs"][n]["profile_train_step"] = profile_step(lambda: train_step(n))
        except Exception as e:                       # noqa: BLE001
            out["archs"][n]["profile_train_step"] = {"error": repr(e)[:300]}
    # autoregressive decode with KV cache (eager, identical code for all archs)
    for n in names:
        m = models[n]
        m.eval()
        rec = {}
        for B in (1, 32):
            torch.cuda.reset_peak_memory_stats()
            decode(m, B, prefill=32, steps=8)      # warmup
            runs = [decode(m, B, check=(i == 0)) for i in range(3)]
            rec[f"bs{B}"] = {"decode_tokens_per_s_median": float(np.median([r["decode_tokens_per_s"] for r in runs])),
                             "decode_ms_per_step_median": float(np.median([r["decode_ms_per_step"] for r in runs])),
                             "range": [float(min(r["decode_tokens_per_s"] for r in runs)), float(max(r["decode_tokens_per_s"] for r in runs))],
                             "prefill_ms_median": float(np.median([r["prefill_ms"] for r in runs])),
                             "peak_mem_gb": max(r["peak_mem_gb"] for r in runs), "kv_cache_gb": runs[0]["kv_cache_gb"],
                             "check_rel_diff_last_logits": runs[0].get("check_rel_diff_last_logits"),
                             "check_top1_agree": runs[0].get("check_top1_agree")}
        out["archs"][n]["decode"] = rec
        print(n, "decode", json.dumps({k: round(v["decode_tokens_per_s_median"]) for k, v in rec.items()}), flush=True)
    # optional: whole-model compile (forward only, identical treatment for every arch)
    if a.full_compile:
        for n in names:
            m = models[n]
            m.eval()
            counters.clear()
            try:
                fm = torch.compile(m, dynamic=False)

                def ff():
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        fm(X[64])
                ff()
                ff()
                dt = sync_time(ff, 15)
                out["archs"][n]["full_compile_fwd_bs64"] = {"ms": 1000 * dt, "tokens_per_s": 64 * 512 / dt,
                                                           "graph_breaks": int(sum(counters["graph_break"].values())),
                                                           "reasons": {k[:120]: v for k, v in counters["graph_break"].items()}}
            except Exception as e:                   # noqa: BLE001
                out["archs"][n]["full_compile_fwd_bs64"] = {"error": repr(e)[:300]}
    p = RES4 / a.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, default=float))
    for n in names:
        t = out["archs"][n]["timing"]
        print(f"{n:11s} train {t['train_tokens_per_s']['median']:9.0f} tok/s  fwd64 {t['fwd_bs64_tokens_per_s']['median']:9.0f}  "
              f"bs1 {t['fwd_bs1_ms']['median']:.2f} ms  train peak+ {t['train_peak_above_resident_gb']['median']:.2f} GB  "
              f"boundary {out['archs'][n]['boundary_op_ms']:.3f} ms", flush=True)


if __name__ == "__main__":
    main()
