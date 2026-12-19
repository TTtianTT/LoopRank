"""Likelihood-based multiple-choice scoring (lm-evaluation-harness rules) under arbitrary loop policies."""
from __future__ import annotations

import gzip
import json

import numpy as np
import torch

from .loops import natural_trajectory, run_policy


def load_mc(path, n_items=None, seed=None):
    items = [json.loads(x) for x in gzip.open(path, "rt")]
    if n_items is not None and n_items < len(items):
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(len(items), n_items, replace=False))
        items = [items[i] for i in keep]
    return items


def flatten(items):
    """One row per (item, choice): ids, continuation start/len, char length, item index, choice index."""
    rows = []
    for i, it in enumerate(items):
        for j, e in enumerate(it["enc"]):
            rows.append((i, j, e["ids"], e["cont_start"], e["cont_len"], e["char_len"]))
    return rows


@torch.no_grad()
def score(lm, items, policies, batch_tokens=16384, pad_id=0, on_batch=None, first=None):
    """Returns {policy_name: ll [n_rows]} (sum of continuation log-probs) and the row table.
    Optional (v2 diagnostics; defaults leave the v1 scorer unchanged):
      on_batch(sel_rows, ids, am, rows) is called before the policies of each batch run (e.g. to set position masks);
      first: dict that receives {policy_name: ll of the first continuation token [n_rows]}."""
    rows = flatten(items)
    order = np.argsort([-len(r[2]) for r in rows], kind="stable")
    out = {p.name: np.zeros(len(rows), np.float64) for p in policies}
    if first is not None:
        first.update({p.name: np.zeros(len(rows), np.float64) for p in policies})
    i = 0
    while i < len(order):
        L = len(rows[order[i]][2])
        bs = max(1, batch_tokens // L)
        sel = order[i:i + bs]
        i += bs
        n = max(len(rows[k][2]) for k in sel)
        ids = torch.full((len(sel), n), pad_id, dtype=torch.long)
        am = torch.zeros((len(sel), n), dtype=torch.long)
        rr, pp, tt, owner = [], [], [], []
        for b, k in enumerate(sel):
            seq = rows[k][2]
            ids[b, :len(seq)] = torch.tensor(seq)
            am[b, :len(seq)] = 1
            cs, cl = rows[k][3], rows[k][4]
            for q in range(cs, cs + cl):        # position q-1 predicts token q
                rr.append(b)
                pp.append(q - 1)
                tt.append(seq[q])
                owner.append(b)
        if on_batch is not None:
            on_batch(sel, ids, am, rows)
        ctx = lm.prepare(ids, am)
        ctx["valid"] = ctx["attention_mask"].bool()
        traj = natural_trajectory(lm, ctx)
        rr_t = torch.tensor(rr, device=lm.device)
        pp_t = torch.tensor(pp, device=lm.device)
        tt_t = torch.tensor(tt, device=lm.device)
        own = torch.tensor(owner, device=lm.device)
        if first is not None:     # row of position q-1 predicts token q; the first continuation token is q = cont_start
            isfirst = torch.tensor([q + 1 == rows[sel[b]][3] for b, q in zip(rr, pp)], device=lm.device)
        for pol in policies:
            h, _ = run_policy(lm, ctx, traj, pol)
            lp = torch.log_softmax(lm.readout(h[rr_t, pp_t]).float(), -1)
            tok = lp.gather(-1, tt_t.unsqueeze(-1)).squeeze(-1)
            ll = torch.zeros(len(sel), device=lm.device, dtype=torch.float64).index_add_(0, own, tok.double())
            out[pol.name][sel] = ll.cpu().numpy()
            if first is not None:
                f1 = torch.zeros(len(sel), device=lm.device, dtype=torch.float64).index_add_(0, own[isfirst], tok[isfirst].double())
                first[pol.name][sel] = f1.cpu().numpy()
        del traj
    return out, rows


def accuracy(items, rows, ll):
    """Per-item correctness: acc (argmax ll) and acc_norm (argmax ll / char length), harness definitions."""
    n = len(items)
    best = np.full(n, -np.inf)
    bestn = np.full(n, -np.inf)
    arg = np.zeros(n, int)
    argn = np.zeros(n, int)
    for k, (i, j, ids, cs, cl, ch) in enumerate(rows):
        v = ll[k]
        vn = v / max(ch, 1)
        if v > best[i]:
            best[i], arg[i] = v, j
        if vn > bestn[i]:
            bestn[i], argn[i] = vn, j
    gold = np.array([it["gold"] for it in items])
    return (arg == gold).astype(float), (argn == gold).astype(float)
