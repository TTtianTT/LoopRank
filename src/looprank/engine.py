"""Batched evaluation of many policies on one sequence set (shared natural trajectory per batch)."""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from .data import batches
from .loops import natural_trajectory, run_policy
from .metrics import DocAccumulator, ref_stats, shift_labels, token_metrics


@torch.no_grad()
def evaluate(lm, ss, policies_fn, batch_size=32, track=True, log_every=0, tag=""):
    """policies_fn(batch_index_array, B) -> list[Policy] (built per batch, e.g. for shuffles).

    Returns (per-(cfg, doc) frame of token sums, per-cfg diagnostics frame).
    Diagnostics are sums over real tokens: energy kept/total per acting boundary, state errors vs the natural
    trajectory, update and state norms; plus n_real (token count) and body_calls.
    """
    acc = DocAccumulator()
    diag = defaultdict(lambda: defaultdict(float))
    t0 = time.time()
    nb = 0
    for idx, ids, am in batches(ss, batch_size):
        ctx = lm.prepare(ids, am)
        real = ctx["attention_mask"].bool()
        ctx["valid"] = real
        labels, valid = shift_labels(ids.to(lm.device), am.to(lm.device))
        traj = natural_trajectory(lm, ctx)
        ref = ref_stats(lm.readout(traj[lm.T]))
        docs = ss.doc[idx]
        nreal = float(real.sum())
        for pol in policies_fn(idx, len(idx)):
            h, info = run_policy(lm, ctx, traj, pol, track=track)
            tm = token_metrics(lm.readout(h), labels, valid, ref)
            acc.add(pol.name, docs, tm, valid)
            d = diag[pol.name]
            d["n_real"] += nreal
            d["body_calls"] += info["body_calls"]
            for k, (kept, tot) in info["energy"].items():
                d[f"e_kept_b{k}"] += kept
                d[f"e_tot_b{k}"] += tot
            for t, v in info["state_err"].items():
                d[f"state_err_h{t}"] += v
            for k, v in info["upd_norm"].items():
                d[f"upd_norm_b{k}"] += v
            for t, v in info["state_norm"].items():
                d[f"state_norm_h{t}"] += v
            for k, dg in info["diag"].items():
                for kk, vv in dg.items():
                    d[f"{kk}_b{k}"] += vv
        nb += 1
        if log_every and nb % log_every == 0:
            print(f"[{tag}] batch {nb} {time.time() - t0:.1f}s", flush=True)
        del traj, ref
    dg = pd.DataFrame({k: dict(v) for k, v in diag.items()}).T
    dg.index.name = "cfg"
    return acc.to_frame(), dg


def natural_norm_stats(lm, ss, batch_size=32):
    """Mean token norms of h_0..h_T and of updates on a set (used for scale reporting)."""
    sums = defaultdict(float)
    n = 0.0
    with torch.no_grad():
        for idx, ids, am in batches(ss, batch_size):
            ctx = lm.prepare(ids, am)
            m = ctx["attention_mask"].float()
            traj = natural_trajectory(lm, ctx)
            for t, h in enumerate(traj):
                sums[f"h{t}"] += float((h.float().norm(dim=-1) * m).sum())
            for t in range(len(traj) - 1):
                sums[f"d{t}"] += float(((traj[t + 1].float() - traj[t].float()).norm(dim=-1) * m).sum())
            n += float(m.sum())
    return {k: v / n for k, v in sums.items()}


def rows_perm(B: int, seed: int):
    """A derangement of range(B) (no row keeps its own z) — used by the shuffled-z control."""
    if B < 2:
        return torch.arange(B)
    g = np.random.default_rng(seed)
    while True:
        p = g.permutation(B)
        if not np.any(p == np.arange(B)):
            return torch.as_tensor(p)
