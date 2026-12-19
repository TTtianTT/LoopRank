"""Pilot v2 interface trainer: several interfaces trained in one job on shared data streams (PILOT_V2_PLAN.md §7, §8).

Objective (unchanged from v1): mean over valid tokens of KL(p_full ‖ p_bottleneck), frozen backbone, true dynamic
bottleneck at boundaries 1 and 2 (anchor b = h_1), final loop read out in full.

A *stream* is (dataset, seed, batch size): one data order. Every run (interface + optimiser + schedule) is attached to one
stream. Runs on the same stream see exactly the same batches (paired design) and share the stream's natural trajectory
(4 no-grad loops + the full-model distribution), which is computed once per step. The gradient part of several runs is
batched along the batch dimension in groups of `group` runs (independent rows; each run's loss depends only on its own
parameters, so summing the losses gives every run exactly its own gradient).

Per run and evaluation point: running train KL, early-stop-set KL and NLL, gradient-norm mean / max, orthogonality
error, interface statistics, tokens seen, unique sequences seen. Two checkpoint-selection criteria are tracked: the
pre-specified KL criterion (primary, also drives early stopping) and an NLL criterion (diagnostic).
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .common import seed_for
from .data import SeqSet, batches
from .interfaces import Interface
from .loops import _f32, natural_trajectory
from .metrics import shift_labels


@dataclass
class Stream:
    key: str
    ss: SeqSet
    seed: int
    bs: int = 8

    def __post_init__(self):
        self.rng = np.random.default_rng(seed_for("v2-stream", self.ss.name, self.seed))
        self.order = []
        self.seen = set()
        self.steps = 0

    def next(self):
        if len(self.order) < self.bs:
            self.order = self.order + list(self.rng.permutation(len(self.ss.lengths)))
        sel = np.array(sorted(self.order[:self.bs]))
        self.order = self.order[self.bs:]
        self.seen.update(int(i) for i in sel)
        self.steps += 1
        L = int(self.ss.lengths[sel].max())
        ids = torch.as_tensor(self.ss.ids[sel, :L].astype(np.int64))
        am = (torch.arange(L).unsqueeze(0) < torch.as_tensor(self.ss.lengths[sel]).unsqueeze(1)).long()
        return sel, ids, am

    def skip(self, n):
        """Advance by n batches without materialising them (continuation of an earlier run on the same stream:
        the continued run then sees exactly the batches the earlier run would have seen next)."""
        for _ in range(n):
            if len(self.order) < self.bs:
                self.order = self.order + list(self.rng.permutation(len(self.ss.lengths)))
            self.seen.update(int(i) for i in self.order[:self.bs])
            self.order = self.order[self.bs:]
            self.steps += 1


@dataclass
class Run:
    name: str
    iface: Interface
    stream: str
    max_steps: int
    lr_frame: float = 1e-2
    lr_core: float = 1e-2
    lr_gate: float = 1e-2
    prior_steps: int = 0
    meta: dict = field(default_factory=dict)

    def setup(self):
        groups = [{"params": list(self.iface.frames.parameters()), "lr": self.lr_frame}]
        if len(self.iface.cores):
            groups.append({"params": list(self.iface.cores.parameters()), "lr": self.lr_core})
        if len(self.iface.gates):
            groups.append({"params": list(self.iface.gates.parameters()), "lr": self.lr_gate})
        self.opt = torch.optim.Adam(groups)
        S = self.max_steps
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda s: 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * min(s, S) / S)))
        self.step = 0
        self.done = False
        self.bad = 0
        self.curve = []
        self.acc = {"kl": [], "gn": []}
        self.tokens = 0
        self.best = {"kl": {"val": float("inf"), "step": 0, "state": None},
                     "nll": {"val": float("inf"), "step": 0, "state": None}}
        self.units = 0.0          # compute units attributed to this run (loop-forward equivalents)
        self.stop_reason = None


def _snapshot(iface):
    return {k: v.detach().cpu().clone() for k, v in iface.state_dict().items()}


def _prep(lm, ids, am):
    ctx = lm.prepare(ids, am)
    ctx["valid"] = am.to(lm.device).bool()
    labels, valid = shift_labels(ids.to(lm.device), am.to(lm.device))
    return ctx, labels, valid


def _apply(iface, v32, k):
    rec, _ = iface(v32, k)
    return rec


def grouped_forward(lm, runs, nat, ctx_cat, train=True):
    """Loops 3 and 4 for several runs at once. nat[i] = (b, h2) fp32-able tensors of run i's stream batch.
    Returns log-probs [sum B_i, n, V] float32."""
    xs = []
    for run, (b, h2) in zip(runs, nat):
        B32 = _f32(b)
        xs.append((B32 + _apply(run.iface, _f32(h2) - B32, 1)).to(lm.dtype))
    X = torch.cat(xs, 0)
    Y3 = lm.body(X, ctx_cat, 3)
    sizes = [x.shape[0] for x in xs]
    x3 = []
    for run, (b, _), y3 in zip(runs, nat, torch.split(Y3, sizes, 0)):
        B32 = _f32(b)
        x3.append((B32 + _apply(run.iface, _f32(y3) - B32, 2)).to(lm.dtype))
    H4 = lm.body(torch.cat(x3, 0), ctx_cat, 4)
    return torch.log_softmax(_f32(lm.readout(H4)), -1), sizes


def kl_mean(lpf, lp, valid):
    v = valid.to(lp.dtype)
    return ((lpf.exp() * (lpf - lp)).sum(-1) * v).sum() / v.sum()


@torch.no_grad()
def evaluate(lm, runs, ss, bs=16, group=4, which=None):
    """Mean KL(full‖run) and NLL of each run on a SeqSet (also NLL of the full model)."""
    tot = {r.name: {"kl": 0.0, "nll": 0.0} for r in runs}
    n_tok, nll_full = 0.0, 0.0
    for idx, ids, am in batches(ss, bs):
        ctx, labels, valid = _prep(lm, ids, am)
        traj = natural_trajectory(lm, ctx)
        lpf = torch.log_softmax(_f32(lm.readout(traj[lm.T])), -1)
        v = valid.to(lpf.dtype)
        n_tok += float(v.sum())
        nll_full += float((-lpf.gather(-1, labels.unsqueeze(-1)).squeeze(-1) * v).sum())
        for g0 in range(0, len(runs), group):
            grp = runs[g0:g0 + group]
            ids_c = torch.cat([ids] * len(grp), 0)
            am_c = torch.cat([am] * len(grp), 0)
            ctx_c = lm.prepare(ids_c, am_c)
            lp, sizes = grouped_forward(lm, grp, [(traj[1], traj[2])] * len(grp), ctx_c, train=False)
            for run, lpi in zip(grp, torch.split(lp, sizes, 0)):
                tot[run.name]["kl"] += float(((lpf.exp() * (lpf - lpi)).sum(-1) * v).sum())
                tot[run.name]["nll"] += float((-lpi.gather(-1, labels.unsqueeze(-1)).squeeze(-1) * v).sum())
        del traj, lpf
    return {k: {kk: vv / n_tok for kk, vv in d.items()} for k, d in tot.items()}, nll_full / n_tok


def train(lm, streams: dict, runs: list, es_ss: SeqSet, eval_every=50, patience=8, group=4, es_bs=16, log=print,
          min_delta=1e-5):
    """Train all runs to completion (max_steps or early stop on es KL). Returns per-run records."""
    for r in runs:
        r.setup()
    t0 = time.time()
    units_total = 0.0
    # step-0 evaluation
    ev, nf = evaluate(lm, runs, es_ss, bs=es_bs, group=group)
    for r in runs:
        rec = {"step": 0, "train_kl": None, "es_kl": ev[r.name]["kl"], "es_nll": ev[r.name]["nll"], "es_nll_full": nf,
               "t": 0.0, "stats": r.iface.stats()}
        r.curve.append(rec)
        for crit, key in (("kl", "es_kl"), ("nll", "es_nll")):
            r.best[crit] = {"val": rec[key], "step": 0, "state": _snapshot(r.iface)}
    step = 0
    while any(not r.done for r in runs):
        step += 1
        active = [r for r in runs if not r.done]
        nat = {}
        for key in sorted({r.stream for r in active}):
            st = streams[key]
            sel, ids, am = st.next()
            with torch.no_grad():
                ctx, labels, valid = _prep(lm, ids, am)
                traj = natural_trajectory(lm, ctx)
                lpf = torch.log_softmax(_f32(lm.readout(traj[lm.T])), -1)
            nat[key] = {"ids": ids, "am": am, "b": traj[1], "h2": traj[2], "lpf": lpf, "valid": valid,
                        "n_users": sum(1 for r in active if r.stream == key), "seen": len(st.seen)}
            units_total += 4
            for r in active:
                if r.stream == key:
                    r.units += 4.0 / nat[key]["n_users"]
            del traj
        for r in active:
            r.opt.zero_grad(set_to_none=True)
        for g0 in range(0, len(active), group):
            grp = active[g0:g0 + group]
            ids_c = torch.cat([nat[r.stream]["ids"] for r in grp], 0)
            am_c = torch.cat([nat[r.stream]["am"] for r in grp], 0)
            ctx_c = lm.prepare(ids_c, am_c)
            with torch.enable_grad():
                lp, sizes = grouped_forward(lm, grp, [(nat[r.stream]["b"], nat[r.stream]["h2"]) for r in grp], ctx_c)
                losses = []
                for r, lpi in zip(grp, torch.split(lp, sizes, 0)):
                    n = nat[r.stream]
                    losses.append(kl_mean(n["lpf"], lpi, n["valid"]))
                torch.stack(losses).sum().backward()
            for r, l in zip(grp, losses):
                r.acc["kl"].append(float(l))
                r.units += 6.0
                units_total += 6.0
            del lp, losses
        for r in active:
            gn = float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in r.iface.parameters() if p.grad is not None)))
            r.acc["gn"].append(gn)
            r.opt.step()
            r.sched.step()
            r.step += 1
            r.tokens += int(nat[r.stream]["valid"].sum())
        finishing = [r for r in active if r.step % eval_every == 0 or r.step >= r.max_steps]
        if finishing:
            ev, nf = evaluate(lm, finishing, es_ss, bs=es_bs, group=group)
            units_total += 4 * len(es_ss.lengths) / 8 + 2 * len(finishing) * len(es_ss.lengths) / 8
            for r in finishing:
                r.units += 2 * len(es_ss.lengths) / 8 + 4 * len(es_ss.lengths) / 8 / len(finishing)
                rec = {"step": r.step, "train_kl": float(np.mean(r.acc["kl"])), "es_kl": ev[r.name]["kl"],
                       "es_nll": ev[r.name]["nll"], "es_nll_full": nf, "grad_norm_mean": float(np.mean(r.acc["gn"])),
                       "grad_norm_max": float(np.max(r.acc["gn"])), "lr": r.sched.get_last_lr()[0],
                       "tokens_seen": r.tokens, "unique_seqs": len(streams[r.stream].seen), "t": time.time() - t0,
                       "stats": r.iface.stats()}
                rec["gap"] = rec["es_kl"] - rec["train_kl"]
                r.acc = {"kl": [], "gn": []}
                r.curve.append(rec)
                log(f"[{r.name}] step {r.step} train_kl {rec['train_kl']:.4f} es_kl {rec['es_kl']:.4f} "
                    f"es_nll {rec['es_nll']:.4f} gn {rec['grad_norm_mean']:.3g} t {rec['t']:.0f}s")
                improved = False
                for crit, key in (("kl", "es_kl"), ("nll", "es_nll")):
                    if rec[key] < r.best[crit]["val"] - min_delta:
                        r.best[crit] = {"val": rec[key], "step": r.step, "state": _snapshot(r.iface)}
                        if crit == "kl":
                            improved = True
                r.bad = 0 if improved else r.bad + 1
                if r.step >= r.max_steps:
                    r.done, r.stop_reason = True, "max_steps"
                elif r.bad >= patience:
                    r.done, r.stop_reason = True, f"early_stop(patience={patience})"
    elapsed = time.time() - t0
    out = {}
    for r in runs:
        last_eval = r.curve[-1]["step"]
        out[r.name] = {
            "stream": r.stream, "max_steps": r.max_steps, "steps_run": r.step, "prior_steps": r.prior_steps,
            "stop_reason": r.stop_reason, "lr_frame": r.lr_frame, "lr_core": r.lr_core, "lr_gate": r.lr_gate,
            "best_kl_step": r.best["kl"]["step"], "best_kl": r.best["kl"]["val"],
            "best_nll_step": r.best["nll"]["step"], "best_nll": r.best["nll"]["val"],
            "best_kl_at_last_eval": r.best["kl"]["step"] == last_eval and r.stop_reason == "max_steps",
            "saturation_unproven": r.best["kl"]["step"] == last_eval,
            "tokens_seen": r.tokens, "unique_seqs_stream_end": len(streams[r.stream].seen),
            "n_trainable": r.iface.n_trainable(), "theoretical_dof": r.iface.theoretical_dof(),
            "extra_flops_per_token_per_boundary": r.iface.extra_flops_per_token(),
            "compute_units": r.units, "compute_share": r.units / max(units_total, 1e-9),
            "curve": r.curve, "meta": r.meta}
    return out, {"elapsed_s": elapsed, "units_total": units_total, "steps_total": step}, \
        {r.name: r.best for r in runs}
