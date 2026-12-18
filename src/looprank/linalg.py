"""Streaming moments, bases and spectrum statistics (float64 accumulation, numerically stable merges)."""
from __future__ import annotations

import math

import numpy as np
import torch


class Moments:
    """Streaming mean / centred scatter of row vectors with Chan's parallel merge.

    Each ``update`` computes the batch mean and the batch-centred scatter in float32 on the data's device,
    then merges them into float64 accumulators. Avoids the catastrophic cancellation of E[xxᵀ] − μμᵀ when the
    mean is large relative to the spread (post-norm states have large mean components).
    second_moment() = E[xxᵀ] (uncentred), cov() = E[(x−μ)(x−μ)ᵀ].
    """

    def __init__(self, d: int, device="cpu"):
        self.d = d
        self.n = 0
        self.mean = torch.zeros(d, dtype=torch.float64, device=device)
        self.M2 = torch.zeros(d, d, dtype=torch.float64, device=device)
        self.sq_norm_sum = 0.0          # Σ‖x‖² (for energy fractions)

    @torch.no_grad()
    def update(self, X: torch.Tensor):
        X = X.reshape(-1, X.shape[-1])
        nb = X.shape[0]
        if nb == 0:
            return
        Xf = X.float() if X.dtype in (torch.bfloat16, torch.float16) else X   # bf16 -> fp32; fp64 kept
        mb = Xf.mean(0)
        C = Xf - mb
        Sb = (C.T @ C).double()
        mb = mb.double().to(self.mean.device)
        Sb = Sb.to(self.M2.device)
        n = self.n
        tot = n + nb
        delta = mb - self.mean
        self.mean = self.mean + delta * (nb / tot)
        self.M2 = self.M2 + Sb + torch.outer(delta, delta) * (n * nb / tot)
        self.n = tot
        self.sq_norm_sum += float(Xf.double().square().sum())

    def cov(self):
        return self.M2 / max(self.n, 1)

    def second_moment(self):
        return self.cov() + torch.outer(self.mean, self.mean)

    def state(self):
        return {"n": self.n, "mean": self.mean.cpu().numpy(), "M2": self.M2.cpu().numpy(), "sq": self.sq_norm_sum}

    @classmethod
    def from_state(cls, st, device="cpu"):
        m = cls(len(st["mean"]), device)
        m.n = int(st["n"])
        m.mean = torch.as_tensor(st["mean"], dtype=torch.float64, device=device)
        m.M2 = torch.as_tensor(st["M2"], dtype=torch.float64, device=device)
        m.sq_norm_sum = float(st["sq"])
        return m

    def merge(self, other: "Moments"):
        if other.n == 0:
            return self
        n, nb = self.n, other.n
        tot = n + nb
        delta = other.mean.to(self.mean.device) - self.mean
        self.mean = self.mean + delta * (nb / tot)
        self.M2 = self.M2 + other.M2.to(self.M2.device) + torch.outer(delta, delta) * (n * nb / tot)
        self.n = tot
        self.sq_norm_sum += other.sq_norm_sum
        return self


def eig_desc(S):
    """Eigen-decomposition of a symmetric PSD matrix (float64), eigenvalues descending, clipped at 0."""
    S = torch.as_tensor(S, dtype=torch.float64)
    S = 0.5 * (S + S.T)
    w, V = torch.linalg.eigh(S)
    w = w.flip(0).clamp(min=0)
    V = V.flip(1)
    return w, V


def top_basis(S, r: int):
    w, V = eig_desc(S)
    return V[:, :r].float().contiguous()


def bottom_basis(S, r: int):
    w, V = eig_desc(S)
    return V[:, V.shape[1] - r:].float().contiguous() if r else V[:, :0].float()


def haar_orthogonal(d: int, seed: int, device="cpu", dtype=torch.float32):
    """Haar-distributed d×d orthogonal matrix (QR of a Gaussian with sign correction). Columns nested by rank."""
    g = torch.Generator(device="cpu").manual_seed(int(seed) % (2**63 - 1))
    A = torch.randn(d, d, generator=g, dtype=torch.float64)
    Q, R = torch.linalg.qr(A)
    Q = Q * torch.sign(torch.diagonal(R)).unsqueeze(0)
    return Q.to(dtype=dtype, device=device)


def spectrum_stats(eigvals) -> dict:
    """Statistics of a PSD spectrum λ (energies = squared singular values)."""
    lam = np.clip(np.asarray(eigvals, dtype=np.float64), 0, None)
    lam = np.sort(lam)[::-1]
    tot = lam.sum()
    if tot <= 0:
        return {"total": 0.0}
    p = lam / tot
    cum = np.cumsum(p)
    nz = p[p > 0]
    out = {"total": float(tot), "stable_rank": float(tot / lam[0]),
           "entropy_eff_rank": float(np.exp(-(nz * np.log(nz)).sum())),
           "participation_ratio": float(tot**2 / (lam**2).sum())}
    for q in (0.5, 0.9, 0.95, 0.99):
        out[f"rank_{int(q * 100)}"] = int(np.searchsorted(cum, q - 1e-12) + 1)
    return out


def energy_fraction(U, S) -> float:
    """Fraction of the energy of second-moment matrix S captured by span(U): tr(UᵀSU)/tr(S)."""
    U = torch.as_tensor(U, dtype=torch.float64)
    S = torch.as_tensor(S, dtype=torch.float64)
    if U.shape[1] == 0:
        return 0.0
    return float(torch.trace(U.T @ S @ U) / torch.trace(S))


def principal_angles(U1, U2):
    """Principal angles (radians) between span(U1) and span(U2) (orthonormal columns)."""
    U1 = torch.as_tensor(U1, dtype=torch.float64)
    U2 = torch.as_tensor(U2, dtype=torch.float64)
    s = torch.linalg.svdvals(U1.T @ U2).clamp(-1, 1)
    return torch.arccos(s).numpy()


def subspace_overlap(U1, U2) -> float:
    """‖U1ᵀU2‖_F² / min(r1, r2) ∈ [0, 1]; random r-dim subspaces in d dims give ≈ r/d."""
    U1 = torch.as_tensor(U1, dtype=torch.float64)
    U2 = torch.as_tensor(U2, dtype=torch.float64)
    r = min(U1.shape[1], U2.shape[1])
    return float((U1.T @ U2).square().sum() / max(r, 1))


def orthonormalize(W):
    """QR-based orthonormalization with a sign convention (differentiable)."""
    Q, R = torch.linalg.qr(W)
    s = torch.sign(torch.diagonal(R))
    s = torch.where(s == 0, torch.ones_like(s), s)
    return Q * s.unsqueeze(0)


def orth_error(U) -> float:
    U = torch.as_tensor(U, dtype=torch.float64)
    return float((U.T @ U - torch.eye(U.shape[1], dtype=torch.float64)).abs().max())


def local_svd_stats(X: torch.Tensor, ranks=(8, 16, 32, 64, 128)):
    """Per-sequence (local) low-rank statistics of a [n, d] matrix (uncentred)."""
    s = torch.linalg.svdvals(X.float())
    lam = (s.double() ** 2).cpu().numpy()
    st = spectrum_stats(lam)
    cum = np.cumsum(np.sort(lam)[::-1]) / max(lam.sum(), 1e-30)
    for r in ranks:
        st[f"local_energy_r{r}"] = float(cum[min(r, len(cum)) - 1])
    return st, lam


def math_log_ratio(a, b):
    return math.log(a / b)
