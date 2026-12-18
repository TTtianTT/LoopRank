"""Functional bases (Stage 3): downstream-loss gradients at a boundary, Fisher scores, learned projectors.

Gradient evaluation point (PILOT_V1_PLAN §6): for boundary k (x = h_k, y = h_{k+1} = F(x)) the state
h(τ) = x + τ (y − x) is placed at the SAME target position (the output of loop k+1, i.e. the input of loop k+2,
or the readout input when k = T−1); every later loop runs naturally on it; g = ∂L/∂h(τ).
  τ = 1  clean gradient (at the natural output)      τ = 0  start gradient (input x moved to the output slot)
  τ = 0.5 midpoint gradient
L = Σ over valid tokens of next-token NLL with the true labels ('nll'), or of −log p(ŷ) with ŷ sampled from the
full model's own distribution ('fisher', score function → E[ggᵀ] is the Fisher information w.r.t. the state).
KL(p_full‖p) is NOT used for gradients: at the clean point its first derivative is identically zero.
"""
from __future__ import annotations

import torch

from .linalg import orthonormalize
from .loops import Policy, Transition, _f32, run_policy


def boundary_grad(lm, ctx, traj, k: int, tau: float, labels, valid, mode="nll", sampled=None):
    """Returns (g [B, n, d] float32 masked to valid positions' influence, loss value). Requires grad mode."""
    T = lm.T
    x, y = traj[k].detach(), traj[k + 1].detach()
    X, Y = _f32(x), _f32(y)
    s = (X + tau * (Y - X)).to(x.dtype).detach().requires_grad_(True)
    h = s
    with torch.enable_grad():
        for t in range(k + 2, T + 1):
            h = lm.body(h, ctx, t)
        logits = _f32(lm.readout(h))
        lp = torch.log_softmax(logits, -1)
        tgt = labels if mode == "nll" else sampled
        tok = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        loss = (tok * valid.to(tok.dtype)).sum()
        (g,) = torch.autograd.grad(loss, s)
    return _f32(g), float(loss.detach())


def kl_grad_at(lm, ctx, traj, k, logp_full, valid):
    """Gradient of Σ KL(p_full ‖ p(s)) at s = h_{k+1} (clean). Analytically zero: used only by the pitfall test."""
    s = traj[k + 1].detach().clone().requires_grad_(True)
    h = s
    with torch.enable_grad():
        for t in range(k + 2, lm.T + 1):
            h = lm.body(h, ctx, t)
        lp = torch.log_softmax(_f32(lm.readout(h)), -1)
        kl = ((logp_full.exp() * (logp_full - lp)).sum(-1) * valid.to(lp.dtype)).sum()
        (g,) = torch.autograd.grad(kl, s)
    return g


class LearnedProjector(torch.nn.Module):
    """U = QR(W) (exactly orthonormal columns at every step); only W is trainable."""

    def __init__(self, U0: torch.Tensor):
        super().__init__()
        self.W = torch.nn.Parameter(U0.detach().clone().float())

    def U(self):
        return orthonormalize(self.W)


def bottleneck_policy_from(U, boundaries, name="learned"):
    return Policy(name, {k: Transition("bottleneck", U=U) for k in boundaries})


def kl_loss_for_policy(lm, ctx, traj, pol: Policy, logp_full, valid):
    """Mean token KL(p_full ‖ p_pol) over valid tokens, differentiable w.r.t. the policy's tensors."""
    with torch.enable_grad():
        h, _ = run_policy(lm, ctx, traj, pol)
        lp = torch.log_softmax(_f32(lm.readout(h)), -1)
        v = valid.to(lp.dtype)
        kl = ((logp_full.exp() * (logp_full - lp)).sum(-1) * v).sum() / v.sum()
    return kl
