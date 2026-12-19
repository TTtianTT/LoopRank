"""Pilot v2 Stage 9 paired-trajectory diagnostics (mechanism only; open-loop variants are oracle diagnostics).

For a policy with transitions at boundaries 1 and/or 2, run the loops and record, for every loop t = 2..4, the
deviation of the intervened trajectory from the natural one, both after the loop's shared RMSNorm (post-norm state h_t)
and before it (pre-norm residual stream at the end of the loop, p_t):
    ‖h'_t − h_t‖, ‖h'_t − h_t‖/‖h_t‖, cos(h'_t, h_t), ‖p'_t − p_t‖, ‖p'_t − p_t‖/‖p_t‖
and the final output KL(full ‖ policy). 'out_t*' = loop output before that boundary's own transition (propagated error),
'post_t*' = state carried on after the transition (propagated + newly injected error). Modes:
  'closed'   true closed-loop intervention (every compression acts on the actually-propagated state)
  'inject2'  teacher-forced / open-loop diagnostic: the boundary-2 compression error is computed on the NATURAL
             trajectory, e2 = T2(h2, h3) − h3, and added to the propagated state: x3' = F(x2') + e2.
"""
from __future__ import annotations

import torch

from .loops import Policy, _f32


def body_pre(lm, x, ctx, t):
    """(pre-norm residual at the end of loop t, post-norm state). Works for OuroLoop; toy models return (None, body)."""
    if not hasattr(lm, "core"):
        return None, lm.body(x, ctx, t)
    h = x
    for layer in lm.core.layers[: lm.L]:
        h = layer(h, attention_mask=ctx["mask"], position_ids=ctx["position_ids"], past_key_value=None,
                  use_cache=False, cache_position=ctx["cache_position"], position_embeddings=ctx["pe"],
                  current_ut=t - 1)
    return h, lm.core.norm(h)


def natural_with_pre(lm, ctx):
    post, pre = [lm.entry(ctx)], [None]
    for t in range(1, lm.T + 1):
        p, h = body_pre(lm, post[-1], ctx, t)
        post.append(h)
        pre.append(p)
    return post, pre


def _stats(new, ref, w):
    N, R = _f32(new), _f32(ref)
    e = (N - R).norm(dim=-1)
    rn = R.norm(dim=-1)
    cos = (N * R).sum(-1) / (N.norm(dim=-1) * rn + 1e-12)
    return {"err": float((e * w).sum()), "rel": float((e / (rn + 1e-12) * w).sum()), "cos": float((cos * w).sum()),
            "norm": float((N.norm(dim=-1) * w).sum())}


@torch.no_grad()
def trace(lm, ctx, post, pre, pol: Policy, mode="closed"):
    """Returns (final post-norm state, {f'{kind}_t{t}_{stat}': sum over valid tokens})."""
    w = ctx["valid"].to(_f32(post[1]).dtype) if ctx.get("valid") is not None else torch.ones(post[0].shape[:2], device=post[0].device)
    aux = {"b": post[1], "h0": post[0], "valid": ctx.get("valid")}
    out = {}
    acts = pol.acts
    if not acts:
        return post[lm.T], out
    k0 = acts[0]
    state = post[k0]
    for k in range(k0, lm.T):
        if k == k0:
            y, p = post[k + 1], pre[k + 1]
        else:
            p, y = body_pre(lm, state, ctx, k + 1)
        tr = pol.trans.get(k)
        if tr is not None and tr.kind != "identity":
            if mode == "inject2" and k == 2 and k0 == 1:
                nat_new, _ = tr(post[2], post[3], aux)
                new = (y.float() + (nat_new.float() - post[3].float())).to(y.dtype)
            else:
                new, _ = tr(state, y, aux)
        else:
            new = y
        if k > k0:   # loop output before this boundary's transition: the error propagated from earlier boundaries
            for kk, v in _stats(y, post[k + 1], w).items():
                out[f"out_t{k + 1}_{kk}"] = v
        for kk, v in _stats(new, post[k + 1], w).items():
            out[f"post_t{k + 1}_{kk}"] = v
        if p is not None and pre[k + 1] is not None and k > k0:
            for kk, v in _stats(p, pre[k + 1], w).items():
                out[f"pre_t{k + 1}_{kk}"] = v
        state = new
    return state, out
