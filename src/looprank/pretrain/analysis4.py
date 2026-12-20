"""Pilot v4 diagnostics helpers (PILOT_V4_PLAN.md §6).

per-call gradient decomposition: the shared stack F is applied T times; g_t is the gradient that flows into the shared
parameters through call t only. Each call gets its own detached copy of the parameters (torch.func.functional_call),
so one backward pass yields g_1 … g_T separately, and Σ_t g_t equals the ordinary gradient of the shared parameters
(verified in tests/test_v4.py and on GPU in scripts/v4_mechanism.py).
"""
from __future__ import annotations

import torch
from torch.func import functional_call


class PerCallStack:
    """Drop-in replacement for ``model.stack_fn`` that records a separate parameter copy per call."""

    def __init__(self, stack):
        self.stack = stack
        self.calls: list[dict] = []

    def __call__(self, x, cos, sin):
        params = {n: p.detach().clone().requires_grad_(True) for n, p in self.stack.named_parameters()}
        self.calls.append(params)
        return functional_call(self.stack, params, (x, cos, sin))


def per_call_grads(model, ids, labels, bhook=None):
    """Returns (loss, [ {param name: grad through call t} for t = 1..T ]). The model's own stack parameters receive no
    gradient here (only the copies do); the embedding receives its normal gradient."""
    old = model.stack_fn
    pcs = PerCallStack(model.stack)
    model.stack_fn = pcs
    try:
        loss, _, _ = model(ids, labels, bhook=bhook) if bhook is not None else model(ids, labels)
        loss.backward()
    finally:
        model.stack_fn = old
    grads = [{n: (p.grad if p.grad is not None else torch.zeros_like(p)) for n, p in c.items()} for c in pcs.calls]
    return loss.detach(), grads


def flat(gd: dict, names=None):
    names = names or sorted(gd)
    return torch.cat([gd[n].reshape(-1).float() for n in names])


def cos(a: torch.Tensor, b: torch.Tensor):
    """float64 (float32 matmul may run in TF32 / bf16 under set_float32_matmul_precision("high"/"medium"))."""
    a, b = a.double(), b.double()
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-300))


def stiefel_tangent(U: torch.Tensor, G: torch.Tensor):
    """Projection of a Euclidean gradient G onto the tangent space of the Stiefel manifold at U (UᵀU = I)."""
    S = U.t() @ G
    return G - U @ (S + S.t()) / 2
