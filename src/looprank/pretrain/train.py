"""Pilot v3 training loop (PILOT_V3_PLAN.md §6): AdamW + WSD schedule, bf16 autocast, single GPU, fixed batches.

A run is fully described by a JSON config (``RunConfig``); results go to results/pilot_v3/<stage>/<name>/ (small,
committed) and checkpoints to cache/pilot_v3/ckpt/<stage>/<name>/ (never committed).
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

from .data import EvalSet, TrainStream
from .flops import flops_per_token, param_counts
from .model import ArchConfig, LMConfig, LoopLM, orth

ROOT = Path(__file__).resolve().parents[3]
RES3 = ROOT / "results" / "pilot_v3"
CK3 = ROOT / "cache" / "pilot_v3" / "ckpt"
RES4 = ROOT / "results" / "pilot_v4"
CK4 = ROOT / "cache" / "pilot_v4" / "ckpt"
RES5 = ROOT / "results" / "pilot_v5"
CK5 = ROOT / "cache" / "pilot_v5" / "ckpt"
ROOTS = {"v3": (RES3, CK3), "v4": (RES4, CK4), "v5": (RES5, CK5)}


@dataclass
class RunConfig:
    name: str
    stage: str = "screen"
    arch: dict = field(default_factory=dict)
    lm: dict = field(default_factory=dict)
    seed: int = 0
    lr: float = 1e-3
    steps: int = 1536
    batch_seqs: int = 128
    warmup: int = 100
    decay_frac: float = 0.2
    wd: float = 0.1
    betas: tuple = (0.9, 0.95)
    clip: float = 1.0
    eval_tokens_m: tuple = (5, 10, 25, 50, 75)      # + stable end + final (always)
    save_tokens_m: tuple = ()                        # extra checkpoints WITH optimizer state (e.g. 75 for P5)
    compile: bool = False
    eval_sets: tuple = ("dev3",)
    eval_bs: int = 64
    log_every: int = 25
    init_from: str | None = None                     # checkpoint to start from (P5); loads backbone (+opt if same arch)
    init_U: str | None = None                        # .npy frame for U (P5 PCA init)
    resume_step: int = 0                             # P5: continue the WSD schedule from this step
    profile_steps: int = 0                           # smoke: time fwd/bwd/opt/QR with synchronisation
    max_steps_this_job: int = 0                      # smoke: stop early (0 = run to the end)
    keep_final_optimizer: bool = False
    # ---- Pilot v4 (defaults reproduce v3 exactly)
    pilot: str = "v3"                                # results/pilot_<v>/ and cache/pilot_<v>/ckpt/
    train_data: str = "train3"                       # train3 | train4 (data.TRAIN_FILES)
    stream_tag: int = 3                              # window-permutation tag (3 = v3 order; 4 = v4 long runs)
    save_model_tokens_m: tuple = ()                  # model-only checkpoints (no optimizer state)
    stable_end_opt: bool = True                      # v3 saved the stable-end checkpoint WITH optimizer state
    eval_in_decay: bool = False                      # v3 dropped eval points inside the decay phase
    # ---- Pilot v5 (defaults reproduce v4 exactly)
    save_stable_end: bool = True                     # v5 short runs skip the stable-end checkpoint (disk budget)

    @property
    def tokens_per_step(self):
        return self.batch_seqs * 512


def lr_at(step, cfg: RunConfig):
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    decay_start = int(round(cfg.steps * (1 - cfg.decay_frac)))
    if step < decay_start:
        return cfg.lr
    return cfg.lr * max(0.0, (cfg.steps - step) / max(1, cfg.steps - decay_start))


def build(cfg: RunConfig, device="cuda"):
    lm = LMConfig(**cfg.lm)
    arch = ArchConfig(**cfg.arch)
    U_init = np.load(cfg.init_U) if cfg.init_U else None
    model = LoopLM(lm, arch, seed=cfg.seed, U_init=U_init).to(device)
    return model


def make_optimizer(model: LoopLM, cfg: RunConfig):
    decay, no_decay, iface = [], [], []
    seen = set()
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        assert id(p) not in seen, f"duplicate parameter {n}"
        seen.add(id(p))
        if n.startswith(("emb.", "stack.")):
            (decay if p.ndim == 2 else no_decay).append(p)
        else:
            iface.append(p)
    groups = [{"params": decay, "weight_decay": cfg.wd, "name": "decay"},
              {"params": no_decay, "weight_decay": 0.0, "name": "no_decay"}]
    if iface:
        groups.append({"params": iface, "weight_decay": 0.0, "name": "iface"})
    fused = next(model.parameters()).is_cuda
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=tuple(cfg.betas), eps=1e-8, fused=fused)


@torch.no_grad()
def evaluate(model: LoopLM, es: EvalSet, bs=64, z_hook=None, device="cuda", return_tok=False):
    """Per-document sums of NLL (nats) over valid tokens; also top-1 hits. Fixed batch shape."""
    model.eval()
    n_masks = getattr(model, "n_eval_masks", 1)
    if n_masks > 1:        # v5 random-mask models: mean per-document NLL over the fixed evaluation masks (PLAN §5.2)
        rs = []
        for k in range(n_masks):
            model.set_eval_mask(k)
            rs.append(evaluate(_OneMask(model), es, bs=bs, z_hook=z_hook, device=device, return_tok=False))
        model.set_eval_mask(0)
        model.train()
        nd = np.mean([r["nll_doc"] for r in rs], 0)
        td = np.mean([r["top1_doc"] for r in rs], 0)
        return {"nll_doc": nd, "top1_doc": td, "ntok_doc": es.ntok_doc, "nll": float(nd.sum() / es.ntok_doc.sum()),
                "top1": float(td.sum() / es.ntok_doc.sum()), "nll_per_mask": [r["nll"] for r in rs]}
    nll_doc = np.zeros(es.n_docs)
    top1_doc = np.zeros(es.n_docs)
    tok_out = [] if return_tok else None
    for s, k, x, y in es.batches(bs):
        x, y = x.to(device), y.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = model(x, z_hook=z_hook)
        lg = lg.float()
        nll = Fn.cross_entropy(lg.view(-1, lg.shape[-1]), y.view(-1), ignore_index=-100, reduction="none").view(y.shape)
        hit = (lg.argmax(-1) == y) & (y >= 0)
        nll_w = nll[:k].sum(1).double().cpu().numpy()
        hit_w = hit[:k].sum(1).double().cpu().numpy()
        d = es.doc_of[s:s + k]
        np.add.at(nll_doc, d, nll_w)
        np.add.at(top1_doc, d, hit_w)
        if return_tok:
            tok_out.append(nll[:k].cpu())
    model.train()
    return {"nll_doc": nll_doc, "top1_doc": top1_doc, "ntok_doc": es.ntok_doc,
            "nll": float(nll_doc.sum() / es.ntok_doc.sum()), "top1": float(top1_doc.sum() / es.ntok_doc.sum()),
            **({"tok": tok_out} if return_tok else {})}


class _OneMask:
    """Wrapper that hides n_eval_masks (so that ``evaluate`` evaluates the currently selected mask once)."""

    n_eval_masks = 1

    def __init__(self, m):
        self.m = m

    def __call__(self, *a, **k):
        return self.m(*a, **k)

    def eval(self):
        self.m.eval()

    def train(self):
        self.m.train()


@torch.no_grad()
def diagnostics(model: LoopLM, x, device="cuda"):
    """Per-loop hidden norms, relative update norms, latent / gate statistics, orthogonality error."""
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, tr = model(x.to(device), trace=True)
    model.train()
    out = {}
    hs = [tr[k].float() for k in sorted([k for k in tr if k.startswith("h")], key=lambda s: int(s[1:]))]
    for t, h in enumerate(hs, 1):
        out[f"norm_h{t}"] = float(h.norm(dim=-1).mean())
        if t > 1:
            out[f"relupd_h{t}"] = float(((h - hs[t - 2]).norm(dim=-1) / hs[t - 2].norm(dim=-1).clamp_min(1e-6)).mean())
    for k in sorted(tr):
        if k[0] in "zug" and k[1:].isdigit():
            v = tr[k].float()
            if k[0] == "g":
                out[f"{k}_mean"] = float(v.mean())
                out[f"{k}_std"] = float(v.std())
                out[f"{k}_sat"] = float(((v < 0.05) | (v > 0.95)).float().mean())
            else:
                out[f"norm_{k}"] = float(v.norm(dim=-1).mean())
    if model.U_raw is not None:
        U = model.U()
        out["orth_err"] = float((U.t() @ U - torch.eye(U.shape[1], device=U.device)).norm())
        out["Uraw_orth_err"] = float((model.U_raw.t() @ model.U_raw - torch.eye(U.shape[1], device=U.device)).norm())
    if hasattr(model, "v5_stats"):
        out.update(model.v5_stats())
    return out


def _ckpt_path(cfg: RunConfig, tag):
    p = ROOTS[cfg.pilot][1] / cfg.stage / cfg.name
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{tag}.pt"


def save_ckpt(model, opt, cfg, step, tag, with_opt):
    t = time.time()
    sd = {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "step": step, "cfg": asdict(cfg),
          "describe": model.describe()}
    if with_opt:
        sd["opt"] = opt.state_dict()
    path = _ckpt_path(cfg, tag)
    torch.save(sd, path)
    return str(path), time.time() - t


def train(cfg: RunConfig, device="cuda", log=print):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out_dir = ROOTS[cfg.pilot][0] / cfg.stage / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    t_start = time.time()
    model = build(cfg, device)
    lmc, arch = model.cfg, model.arch
    start_step = 0
    if cfg.init_from:
        sd = torch.load(cfg.init_from, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(sd["model"], strict=False)
        assert all(not k.startswith(("emb.", "stack.")) for k in missing), missing
        log(f"init_from {cfg.init_from}: missing {missing} unexpected {unexpected}")
        start_step = cfg.resume_step
    opt = make_optimizer(model, cfg)
    if cfg.init_from and cfg.resume_step:
        sd_opt = sd.get("opt")
        if sd_opt is not None:
            # backbone groups (decay, no_decay) are restored; a newly added interface group starts fresh
            cur = opt.state_dict()
            n_old = len(sd_opt["param_groups"])
            if n_old == len(cur["param_groups"]):
                opt.load_state_dict(sd_opt)
            else:
                pid_map = {}
                for g_old, g_new in zip(sd_opt["param_groups"][:n_old], cur["param_groups"][:n_old]):
                    for po, pn in zip(g_old["params"], g_new["params"]):
                        pid_map[po] = pn
                state = {pid_map[k]: v for k, v in sd_opt["state"].items() if k in pid_map}
                cur["state"].update(state)
                opt.load_state_dict(cur)
            log(f"optimizer state restored for {n_old} groups")
    if cfg.compile:
        model.stack_fn = torch.compile(model.stack, dynamic=False)
    stream = TrainStream(seed=cfg.seed, batch_seqs=cfg.batch_seqs, data=cfg.train_data, stream_tag=cfg.stream_tag)
    evals = {n: EvalSet(n) for n in cfg.eval_sets}
    diag_x = evals[cfg.eval_sets[0]].X[:16]
    pc = param_counts(lmc, arch)
    fl = flops_per_token(lmc, arch, tokens_per_step=cfg.tokens_per_step)
    meta = {"params": pc, "flops": fl, "n_train_windows": stream.n_windows, "steps_per_epoch": stream.steps_per_epoch,
            "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__, "slurm_job": os.environ.get("SLURM_JOB_ID"), "start_step": start_step,
            "init_backbone_fp": backbone_fingerprint(model) if not cfg.init_from else None,
            "train_files": stream.paths, "stream_tag": cfg.stream_tag}
    log(json.dumps(meta))
    decay_start = int(round(cfg.steps * (1 - cfg.decay_frac)))
    eval_steps = {max(1, int(round(m * 1e6 / cfg.tokens_per_step))): f"{m}M" for m in cfg.eval_tokens_m}
    eval_steps = {k: v for k, v in eval_steps.items() if start_step < k < (cfg.steps if cfg.eval_in_decay else decay_start)
                  and k != decay_start}
    eval_steps[decay_start] = "stable_end"
    eval_steps[cfg.steps] = "final"
    save_steps = {max(1, int(round(m * 1e6 / cfg.tokens_per_step))): f"tok{m}M" for m in cfg.save_tokens_m}
    msave_steps = {max(1, int(round(m * 1e6 / cfg.tokens_per_step))): f"model_tok{m:g}M" for m in cfg.save_model_tokens_m}
    logf = open(out_dir / "log.jsonl", "a" if start_step else "w")
    evf = open(out_dir / "evals.jsonl", "a" if start_step else "w")
    gpu_time = 0.0          # training-only wall time (excludes evals / checkpoints)
    eval_time = 0.0
    ckpt_time = 0.0
    tokens_seen = start_step * cfg.tokens_per_step
    loss_hist, min_loss, bad_run, diverged = [], float("inf"), 0, False
    prof = {"fwd": [], "bwd": [], "opt": [], "qr": [], "data": []}
    torch.cuda.reset_peak_memory_stats()
    v5_step_hook = model.arch.kind == "O" and model.arch.mask_mode != "fixed"
    t_first = None
    stop_at = cfg.steps if not cfg.max_steps_this_job else min(cfg.steps, start_step + cfg.max_steps_this_job)
    step = start_step
    acc = {"loss": 0.0, "gn": 0.0, "n": 0, "ign": 0.0, "loss2": 0.0, "clip": 0.0}
    while step < stop_at:
        t0 = time.time()
        profiling = cfg.profile_steps and (step - start_step) >= 5 and (step - start_step) < 5 + cfg.profile_steps
        x, y = stream.batch(step, device)
        if profiling:
            torch.cuda.synchronize()
            tq = time.time()
            prof["data"].append(tq - t0)
        lr = lr_at(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        if v5_step_hook:
            model.set_train_step(step)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _, _ = model(x, y)
        if profiling:
            torch.cuda.synchronize()
            tf = time.time()
            prof["fwd"].append(tf - tq)
        loss.backward()
        if profiling:
            torch.cuda.synchronize()
            tb = time.time()
            prof["bwd"].append(tb - tf)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
        ign = None
        if model.U_raw is not None and model.U_raw.grad is not None:
            ign = model.U_raw.grad.norm()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if profiling:
            torch.cuda.synchronize()
            to = time.time()
            prof["opt"].append(to - tb)
        model.retract_()
        if profiling:
            torch.cuda.synchronize()
            prof["qr"].append(time.time() - to)
        step += 1
        tokens_seen += cfg.tokens_per_step
        acc["loss"] += loss.detach()
        acc["loss2"] += loss.detach().float() ** 2
        acc["clip"] += (gn.detach() > cfg.clip).float()
        acc["gn"] += gn.detach()
        if ign is not None:
            acc["ign"] += ign.detach()
        acc["n"] += 1
        if step % cfg.log_every == 0 or step == stop_at:
            lval = float(acc["loss"] / acc["n"])
            rec = {"step": step, "tokens": tokens_seen, "lr": lr, "loss": lval, "gnorm": float(acc["gn"] / acc["n"]),
                   "iface_gnorm": float(acc["ign"] / acc["n"]) if model.U_raw is not None else None,
                   "train_s": gpu_time + (time.time() - t0), "wall_s": time.time() - t_start,
                   "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30,
                   "clip_frac": float(acc["clip"] / acc["n"]),
                   "loss_var": max(0.0, float(acc["loss2"] / acc["n"]) - lval ** 2)}
            if cfg.profile_steps:
                try:
                    rec["gpu_util_pct"] = torch.cuda.utilization()
                except Exception:  # noqa: BLE001  (pynvml not installed)
                    rec["gpu_util_pct"] = None
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            acc = {"loss": 0.0, "gn": 0.0, "n": 0, "ign": 0.0, "loss2": 0.0, "clip": 0.0}
            if not math.isfinite(lval):
                diverged = True
            min_loss = min(min_loss, lval)
            bad_run = bad_run + cfg.log_every if lval > min_loss + 2.0 else 0
            if bad_run >= 50:
                diverged = True
            if start_step < 300 <= step < 300 + cfg.log_every and lval >= 7.0:     # R2 plateau failure rule
                log(f"PLATEAU at step {step}: loss {lval}")
                diverged = True
            if diverged:
                log(f"DIVERGED at step {step}: loss {lval}")
                break
        torch.cuda.synchronize() if (step in eval_steps or step in save_steps or step in msave_steps or step == stop_at) else None
        gpu_time += time.time() - t0
        if t_first is None:
            t_first = time.time() - t_start
        if step in save_steps:
            path, dt = save_ckpt(model, opt, cfg, step, save_steps[step], with_opt=True)
            ckpt_time += dt
        if step in msave_steps:
            path, dt = save_ckpt(model, opt, cfg, step, msave_steps[step], with_opt=False)
            ckpt_time += dt
        if step in eval_steps:
            te = time.time()
            rec = {"step": step, "tokens": tokens_seen, "tag": eval_steps[step], "train_s": gpu_time,
                   "gpu_h_train": gpu_time / 3600, "train_flops": fl["train"] * tokens_seen}
            for n, es in evals.items():
                r = evaluate(model, es, bs=cfg.eval_bs, device=device)
                rec[f"{n}_nll"] = r["nll"]
                rec[f"{n}_top1"] = r["top1"]
                if "nll_per_mask" in r:
                    rec[f"{n}_nll_per_mask"] = r["nll_per_mask"]
                if eval_steps[step] in ("final", "stable_end"):
                    np.savez(out_dir / f"perdoc_{n}_{eval_steps[step]}.npz", nll_doc=r["nll_doc"], ntok_doc=r["ntok_doc"],
                             top1_doc=r["top1_doc"])
            rec.update(diagnostics(model, diag_x, device))
            eval_time += time.time() - te
            rec["eval_s"] = time.time() - te
            evf.write(json.dumps(rec) + "\n")
            evf.flush()
            log(f"[{cfg.name}] step {step} {eval_steps[step]} " + " ".join(f"{k}={v:.4f}" for k, v in rec.items()
                                                                           if k.endswith("_nll")))
            if eval_steps[step] == "stable_end" and cfg.save_stable_end:
                path, dt = save_ckpt(model, opt, cfg, step, "stable_end", with_opt=cfg.stable_end_opt)
                ckpt_time += dt
    final_tag = "final" if step == cfg.steps and not diverged else f"partial_step{step}"
    if not cfg.max_steps_this_job or step == cfg.steps:
        path, dt = save_ckpt(model, opt, cfg, step, final_tag, with_opt=cfg.keep_final_optimizer or diverged)
        ckpt_time += dt
    summ = {"name": cfg.name, "stage": cfg.stage, "status": "DIVERGED" if diverged else ("COMPLETED" if step == cfg.steps else "PARTIAL"),
            "steps_done": step, "tokens_seen": tokens_seen, "unique_tokens": tokens_seen, "epochs": tokens_seen / (stream.n_windows * 512),
            "train_s": gpu_time, "eval_s": eval_time, "ckpt_s": ckpt_time, "wall_s": time.time() - t_start,
            "first_step_s": t_first, "tokens_per_s_train": (step - start_step) * cfg.tokens_per_step / max(gpu_time, 1e-9),
            "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30, "params": pc, "flops": fl,
            "train_flops_total": fl["train"] * tokens_seen, "meta": meta}
    if cfg.profile_steps:
        summ["profile_ms"] = {k: 1000 * float(np.median(v)) if v else None for k, v in prof.items()}
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=1))
    logf.close()
    evf.close()
    log(json.dumps({k: v for k, v in summ.items() if k not in ("params", "flops", "meta")}))
    return summ


def backbone_fingerprint(model: LoopLM):
    import hashlib
    h = hashlib.sha256()
    for n, p in model.named_parameters():
        if n.startswith(("emb.", "stack.")):
            h.update(n.encode())
            h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()
