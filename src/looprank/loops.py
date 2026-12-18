"""Explicit loop execution for looped Transformers, with per-boundary state transitions.

Notation (PILOT_V1_PLAN.md §1):
    h_0 = entry(ids)                        loop entry (token embedding for Ouro)
    h_t = F(h_{t-1}),  t = 1..T             F = shared layer stack + shared RMSNorm (post-norm state)
    logits = readout(h_T)
Boundary k (1..T-1) is the transition h_k -> h_{k+1}: input x = h_k, natural output y = F(x).
Boundaries 1..T-2 feed later loops (true recurrent boundaries); boundary T-1 feeds only the readout.

A *policy* maps (k, x, y, aux) -> new state for the boundaries in ``policy.acts``; every other boundary
keeps y. ``run_policy`` executes the closed loop: after the first acting boundary every later loop is
**re-executed** on the intervened state. The loops before the first acting boundary are shared with the
natural trajectory (they are, by construction, identical), which makes sweeps cheap without any
open-loop shortcut. Open-loop (oracle) variants are separate, explicitly labelled policies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import torch


# --------------------------------------------------------------------------------------------- model wrappers
class OuroLoop:
    """Ouro (``modeling_ouro.OuroForCausalLM``) exposed as entry / body / readout.

    ``body`` replays exactly the per-loop code of ``OuroModel.forward`` (decoder layers with the shared causal
    mask + rotary embeddings, then the shared ``norm``) with ``past_key_value=None``/``use_cache=False``.
    Equality with the official forward is audited in Stage 0 (test A).
    """

    def __init__(self, model):
        self.model = model
        self.core = model.model
        self.lm_head = model.lm_head
        self.T = int(self.core.total_ut_steps)
        self.L = int(model.config.num_hidden_layers)
        self.d = int(model.config.hidden_size)
        self.dtype = next(model.parameters()).dtype
        self.device = next(model.parameters()).device

    def prepare(self, input_ids, attention_mask):
        from transformers.masking_utils import create_causal_mask

        core = self.core
        ids = input_ids.to(self.device)
        am = attention_mask.to(self.device)
        h0 = core.embed_tokens(ids)
        cache_position = torch.arange(h0.shape[1], device=h0.device)
        position_ids = cache_position.unsqueeze(0)
        mask = create_causal_mask(config=core.config, input_embeds=h0, attention_mask=am,
                                  cache_position=cache_position, past_key_values=None, position_ids=position_ids)
        pe = core.rotary_emb(h0, position_ids)
        return {"h0": h0, "mask": mask, "position_ids": position_ids, "cache_position": cache_position, "pe": pe,
                "attention_mask": am}

    def entry(self, ctx):
        return ctx["h0"]

    def body(self, x, ctx, t: int):
        """One loop (t is 1-based; it is passed to the layers as current_ut=t-1 exactly as the official code)."""
        h = x
        for layer in self.core.layers[: self.L]:
            h = layer(h, attention_mask=ctx["mask"], position_ids=ctx["position_ids"], past_key_value=None,
                      use_cache=False, cache_position=ctx["cache_position"], position_embeddings=ctx["pe"],
                      current_ut=t - 1)
        return self.core.norm(h)

    def readout(self, h):
        return self.lm_head(h)


# --------------------------------------------------------------------------------------------- trajectories
def natural_trajectory(lm, ctx):
    """[h_0, h_1, ..., h_T] of the unmodified model."""
    traj = [lm.entry(ctx)]
    for t in range(1, lm.T + 1):
        traj.append(lm.body(traj[-1], ctx, t))
    return traj


# --------------------------------------------------------------------------------------------- transitions
def _f32(x):
    """Upcast half-precision states to float32; float32/float64 inputs keep their precision."""
    return x.float() if x.dtype in (torch.bfloat16, torch.float16) else x


@dataclass
class Transition:
    """State transition at one boundary.  All arithmetic in float32; result cast back to the model dtype.

    kind:
      'identity'        new = y (bypass; used for the theoretical rank-d identity)
      'zero'            new = x
      'proj'            new = x + (δ U) Uᵀ                       (update projection, δ = y − x)
      'affine'          new = x + μ + ((δ − μ) U) Uᵀ
      'scal_cur'        new = x + (‖(δU)Uᵀ‖/(‖δ‖+eps)) δ         (current-token energy match)
      'scal_fix'        new = x + α δ
      'normrest'        new = x + (δU)Uᵀ · ‖δ‖/(‖(δU)Uᵀ‖+eps)
      'mean'            new = x + μ
      'bottleneck'      new = a + ((y − a) U) Uᵀ, anchor a = aux['b'] (static state h_1)
      'bn_shuffle'      as bottleneck but z = (y − a)U permuted across batch rows (perm in params)
      'anchor_const'    new = m + ((y − m) U) Uᵀ, constant vector m
      'anchor_emb'      new = h_0 + ((y − h_0) U) Uᵀ
      'noanchor'        new = (y U) Uᵀ
      'openloop_proj'   new = x + (δ_nat U) Uᵀ with δ_nat from the natural trajectory (oracle diagnostic)
    """

    kind: str
    U: Optional[torch.Tensor] = None       # [d, r] float32, orthonormal columns
    mu: Optional[torch.Tensor] = None      # [d]
    alpha: Optional[float] = None
    perm: Optional[torch.Tensor] = None    # [B] for bn_shuffle
    eps: float = 1e-6

    def rank(self):
        return 0 if self.U is None else int(self.U.shape[1])

    def __call__(self, x, y, aux):
        k = self.kind
        if k == "identity":
            return y, {}
        out_dtype = y.dtype
        X, Y = _f32(x), _f32(y)
        diag = {}
        if k == "zero":
            new = X
        elif k in ("proj", "affine", "scal_cur", "normrest", "openloop_proj"):
            D = (_f32(aux["delta_nat"]) if k == "openloop_proj" else Y - X)
            if k == "affine":
                Dc = D - self.mu
                P = self.mu + (Dc @ self.U) @ self.U.T if self.rank() else self.mu.expand_as(D)
            else:
                P = (D @ self.U) @ self.U.T if self.rank() else torch.zeros_like(D)
            if k in ("proj", "affine", "openloop_proj"):
                upd = P
            elif k == "scal_cur":
                upd = D * (P.norm(dim=-1, keepdim=True) / (D.norm(dim=-1, keepdim=True) + self.eps))
            else:  # normrest
                upd = P * (D.norm(dim=-1, keepdim=True) / (P.norm(dim=-1, keepdim=True) + self.eps))
            new = X + upd
        elif k == "scal_fix":
            new = X + self.alpha * (Y - X)
        elif k == "mean":
            new = X + self.mu
        elif k in ("bottleneck", "bn_shuffle", "anchor_const", "anchor_emb", "noanchor"):
            if k in ("bottleneck", "bn_shuffle"):
                a = _f32(aux["b"])
            elif k == "anchor_emb":
                a = _f32(aux["h0"])
            elif k == "anchor_const":
                a = self.mu.view(1, 1, -1)
            else:
                a = None
            V = Y - a if a is not None else Y
            if self.rank():
                z = V @ self.U                              # the ONLY dynamic information passed on: [B, n, r]
                if k == "bn_shuffle":
                    z = z[self.perm.to(z.device)]
                rec = z @ self.U.T
            else:
                z = None
                rec = torch.zeros_like(V)
            new = (a + rec) if a is not None else rec
            m = aux.get("valid")
            w = m.unsqueeze(-1).float() if m is not None else 1.0
            diag["dyn_energy_kept"] = float(((V @ self.U).square() * w).sum()) if self.rank() else 0.0
            diag["dyn_energy_total"] = float((V.square() * w).sum())
        else:
            raise ValueError(k)
        return new.to(out_dtype), diag


@dataclass
class Policy:
    name: str
    trans: Dict[int, Transition] = field(default_factory=dict)   # boundary k -> transition
    readout_at: Optional[int] = None                              # early readout: logits = readout(h_t)
    static_only: bool = False                                    # explicit static-only recurrence

    @property
    def acts(self):
        return sorted(k for k, tr in self.trans.items() if tr.kind != "identity")


def run_policy(lm, ctx, traj, pol: Policy, track: bool = False):
    """Closed-loop execution of ``pol``. Returns (final_state, info). ``traj`` is the natural trajectory.

    info['state_err'][t]  : per-token ‖h'_t − h_t‖ / ‖h_t‖ summed over tokens (t = 2..T), if track
    info['upd_norm'][k]   : summed ‖y − x‖ at boundary k; info['state_norm'][t]: summed ‖h'_t‖
    info['energy'][k]     : (Σ‖new − x‖², Σ‖y − x‖²) at acting boundaries (update energy kept)
    """
    T = lm.T
    info = {"state_err": {}, "upd_norm": {}, "state_norm": {}, "energy": {}, "diag": {}, "body_calls": 0}
    if pol.readout_at is not None:
        return traj[pol.readout_at], info
    aux = {"b": traj[1], "h0": traj[0], "valid": ctx.get("valid")}
    vm = ctx.get("valid")
    vm = vm.float() if vm is not None else torch.ones(traj[0].shape[:2], device=traj[0].device)
    if pol.static_only:
        # Every loop after the first starts from b = h_1 and nothing else is carried.
        y = None
        for t in range(2, T + 1):
            y = lm.body(traj[1], ctx, t)
            info["body_calls"] += 1
        return y, info
    acts = pol.acts
    if not acts:
        return traj[T], info
    k0 = acts[0]
    state = traj[k0]
    for k in range(k0, T):
        if k == k0:
            y = traj[k + 1]                 # natural: x is still the natural state here
        else:
            y = lm.body(state, ctx, k + 1)
            info["body_calls"] += 1
        tr = pol.trans.get(k)
        if tr is not None and tr.kind != "identity":
            aux["delta_nat"] = traj[k + 1] - traj[k]
            new, diag = tr(state, y, aux)
            if track:
                X, Y, N = state.float(), y.float(), new.float()
                info["energy"][k] = (float(((N - X).square().sum(-1) * vm).sum()),
                                     float(((Y - X).square().sum(-1) * vm).sum()))
                info["diag"][k] = diag
        else:
            new = y
        if track:
            ref = traj[k + 1].float()
            nf = new.float()
            info["state_err"][k + 1] = float(((nf - ref).norm(dim=-1) / (ref.norm(dim=-1) + 1e-6) * vm).sum())
            info["upd_norm"][k] = float(((y.float() - state.float()).norm(dim=-1) * vm).sum())
            info["state_norm"][k + 1] = float((nf.norm(dim=-1) * vm).sum())
        state = new
    return state, info


# --------------------------------------------------------------------------------------------- helpers
def proj_policy(name, U_by_k: Dict[int, torch.Tensor], kind="proj", **kw) -> Policy:
    return Policy(name, {k: Transition(kind, U=U, **kw) for k, U in U_by_k.items()})


def bottleneck_policy(name, U_by_k: Dict[int, torch.Tensor], kind="bottleneck", **kw) -> Policy:
    return Policy(name, {k: Transition(kind, U=U, **kw) for k, U in U_by_k.items()})
