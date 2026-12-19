"""Pilot v2 Stage 8 / 9 transitions: projection geometry, 2-D perturbations, matched random controls, position masks.

For the natural update δ = y − x at a boundary and an orthogonal projector P = U Uᵀ (per token):
    a = ‖Pδ‖² / ‖δ‖² = ⟨Pδ, δ⟩/‖δ‖²,   ε = Pδ − aδ,   ⟨ε, δ⟩ = 0,   ‖ε‖² = a(1 − a)‖δ‖².
Conditions (PILOT_V2_PLAN.md §5.2):
    G0 x+δ  G1 x  G2 x+Pδ  G3 x+aδ  G4 x+ε  G5 x+aδ+η (η ⟂ δ, ‖η‖=‖ε‖)  G5r G5 with ⟨η, x̂⊥⟩ = ⟨ε, x̂⊥⟩
    G6 x+δ+ε  G7 x+√a δ  G8 x+aδ−ε  G9 x+Pδ‖δ‖/‖Pδ‖  grid x + αδ + β‖δ‖ĝ (ĝ ⟂ δ unit, random)
Matched controls of any method m (Stage 9): GM (parallel coefficient and orthogonal-residual norm matched per token,
random direction), NM (injected-error norm ‖new_m − y‖ matched, random direction ⟂ δ), BETA (y + β‖δ‖ĝ, β calibrated
for loss / KL matching). Random directions are Gaussian, projected out of δ (and x̂⊥ for G5r), normalised; one fixed
generator seed per (batch, condition-seed) so all conditions of a batch that share a seed share the same draw.
All arithmetic float32 (float64 inputs keep float64); the result is cast back to the model dtype.
"""
from __future__ import annotations

import torch

EPS = 1e-12


def _up(x):
    return x.float() if x.dtype in (torch.bfloat16, torch.float16) else x


def _dot(a, b):
    return (a * b).sum(-1, keepdim=True)


def rand_dir(shape, like, seed, ortho=()):
    """Unit Gaussian directions orthogonal to each (unit) vector field in `ortho` (applied sequentially)."""
    g = torch.Generator(device=like.device).manual_seed(int(seed) % (2**63 - 1))
    G = torch.randn(shape, generator=g, device=like.device, dtype=torch.float32).to(like.dtype)
    for u in ortho:
        G = G - _dot(G, u) * u
    return G / (G.norm(dim=-1, keepdim=True) + EPS)


def unit(v):
    return v / (v.norm(dim=-1, keepdim=True) + EPS)


def decompose(X, Y, U):
    """Returns D, PD, a [..,1], E (= PD − aD)."""
    D = Y - X
    PD = (D @ U) @ U.T if U.shape[1] else torch.zeros_like(D)
    a = _dot(PD, D) / (_dot(D, D) + EPS)
    return D, PD, a, PD - a * D


def geo_diag(X, Y, new, valid):
    """Per-condition geometry sums over valid tokens (divide by n_real at analysis time)."""
    D = Y - X
    dn2 = _dot(D, D) + EPS
    upd = new - X
    par = _dot(upd, D) / dn2
    O = upd - par * D
    xperp = X - _dot(X, unit(D)) * unit(D)
    w = valid.unsqueeze(-1).to(X.dtype) if valid is not None else torch.ones_like(par)
    f = lambda t: float((t * w).sum())  # noqa: E731
    return {"par": f(par), "orth_rel2": f(_dot(O, O) / dn2), "rad_rel": f(_dot(O, unit(xperp)) / dn2.sqrt()),
            "norm_new": f(new.norm(dim=-1, keepdim=True)), "norm_nat": f(Y.norm(dim=-1, keepdim=True)),
            "err_norm": f((new - Y).norm(dim=-1, keepdim=True)), "upd_norm_nat": f(dn2.sqrt())}


class GeoTransition:
    """Stage 8 condition at one boundary. cond ∈ {G0..G9, G5r, grid}; U [d, r] for projection-based conditions."""

    kind = "geo"

    def __init__(self, cond, U=None, alpha=None, beta=None, seed=0):
        self.cond, self.U, self.alpha, self.beta, self.seed = cond, U, alpha, beta, seed

    def __call__(self, x, y, aux):
        out_dtype = y.dtype
        X, Y = _up(x), _up(y)
        c = self.cond
        D = Y - X
        extra = {}
        if c == "G0":
            new = Y
        elif c == "G1":
            new = X
        elif c == "grid":
            g = rand_dir(D.shape, D, self.seed, ortho=(unit(D),))
            new = X + self.alpha * D + self.beta * D.norm(dim=-1, keepdim=True) * g
        else:
            U = self.U.to(X.dtype)
            D, PD, a, E = decompose(X, Y, U)
            if c == "G2":
                new = X + PD
            elif c == "G3":
                new = X + a * D
            elif c == "G4":
                new = X + E
            elif c == "G5":
                g = rand_dir(D.shape, D, self.seed, ortho=(unit(D),))
                new = X + a * D + E.norm(dim=-1, keepdim=True) * g
            elif c == "G5r":
                Dh = unit(D)
                xh = unit(X - _dot(X, Dh) * Dh)
                rho = _dot(E, xh)
                g = rand_dir(D.shape, D, self.seed, ortho=(Dh, xh))
                rest = (_dot(E, E) - rho ** 2).clamp(min=0).sqrt()
                new = X + a * D + rho * xh + rest * g
            elif c == "G6":
                new = X + D + E
            elif c == "G7":
                new = X + a.clamp(min=0).sqrt() * D
            elif c == "G8":
                new = X + a * D - E
            elif c == "G9":
                new = X + PD * (D.norm(dim=-1, keepdim=True) / (PD.norm(dim=-1, keepdim=True) + EPS))
            else:
                raise ValueError(c)
            v = aux.get("valid")
            w = v.unsqueeze(-1).to(X.dtype) if v is not None else torch.ones_like(a)
            extra = {"a": float((a * w).sum()), "eps_rel2": float((_dot(E, E) / (_dot(D, D) + EPS) * w).sum())}
        diag = geo_diag(X, Y, new, aux.get("valid"))
        diag.update(extra)
        return new.to(out_dtype), diag


class MatchedTransition:
    """Stage 9 matched random control of an inner transition (or of nothing, for BETA)."""

    kind = "matched"

    def __init__(self, mode, inner=None, beta=None, seed=0):
        assert mode in ("GM", "NM", "BETA")
        self.mode, self.inner, self.beta, self.seed = mode, inner, beta, seed

    def __call__(self, x, y, aux):
        out_dtype = y.dtype
        X, Y = _up(x), _up(y)
        D = Y - X
        Dh = unit(D)
        g = rand_dir(D.shape, D, self.seed, ortho=(Dh,))
        if self.mode == "BETA":
            new = Y + self.beta * D.norm(dim=-1, keepdim=True) * g
        else:
            nm, _ = self.inner(x, y, aux)
            NM = _up(nm)
            if self.mode == "GM":
                upd = NM - X
                par = _dot(upd, D) / (_dot(D, D) + EPS)
                on = (upd - par * D).norm(dim=-1, keepdim=True)
                new = X + par * D + on * g
            else:  # NM
                new = Y + (NM - Y).norm(dim=-1, keepdim=True) * g
        return new.to(out_dtype), geo_diag(X, Y, new, aux.get("valid"))


class MaskedTransition:
    """Apply `inner` only at positions where `self.mask` ([B, n] bool, set by the caller per batch) is True;
    elsewhere the natural output y is kept. Mechanism diagnostics only (e.g. context-only compression)."""

    kind = "masked"

    def __init__(self, inner):
        self.inner = inner
        self.mask = None

    def __call__(self, x, y, aux):
        new, diag = self.inner(x, y, aux)
        if self.mask is None:
            return new, diag
        m = self.mask.to(new.device).unsqueeze(-1)
        return torch.where(m, new, y), diag


@torch.no_grad()
def identity_checks(X, Y, U, valid=None):
    """Numerical identities of the decomposition (float32 and float64): max errors over tokens."""
    out = {}
    for name, dt in (("fp32", torch.float32), ("fp64", torch.float64)):
        Xd, Yd, Ud = X.to(dt), Y.to(dt), U.to(dt)
        D, PD, a, E = decompose(Xd, Yd, Ud)
        dn = D.norm(dim=-1, keepdim=True)
        m = valid.bool() if valid is not None else torch.ones(D.shape[:-1], dtype=torch.bool, device=D.device)
        cosED = (_dot(E, D) / (E.norm(dim=-1, keepdim=True) * dn + EPS)).squeeze(-1)[m]
        rel_norm = ((_dot(E, E) - a * (1 - a) * dn ** 2).abs() / (dn ** 2 + EPS)).squeeze(-1)[m]
        recon = ((a * D + E - PD).norm(dim=-1) / (dn.squeeze(-1) + EPS))[m]
        out[name] = {"max_abs_cos_eps_delta": float(cosED.abs().max()), "max_rel_norm_identity_err": float(rel_norm.max()),
                     "max_rel_recon_err": float(recon.max()), "a_mean": float(a.squeeze(-1)[m].mean()),
                     "a_var": float(a.squeeze(-1)[m].var()), "a_min": float(a.squeeze(-1)[m].min()),
                     "a_max": float(a.squeeze(-1)[m].max())}
    return out
