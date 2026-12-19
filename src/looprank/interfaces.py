"""Pilot v2 learned compression interfaces for the true dynamic bottleneck (PILOT_V2_PLAN.md §8, §9).

Every interface maps the dynamic state v = y − b (b = h_1, the static anchor) at a recurrent boundary k to

    z   = Q_vᵀ v                         (r numbers per token: the ONLY dynamic information carried on)
    z'  = g(z) ⊙ z                       (optional low-dimensional gate, Stage 12; g ≡ 1 otherwise)
    x   = b + Q_w · M · z'

with column-orthonormal frames Q_w = QR(W̃), Q_v = QR(Ṽ) (d×r) and an r×r core M. Families:

    M1   Q_w = Q_v (tied), M = I                    orthogonal projection (v1 learned projector)
    M2g  tied, M = s·I (one learnable scalar)        M2d  tied, M = diag(s)
    M3a  Q_w, Q_v independent, M = I                 M3   independent frames, full M  (== any rank-r W Vᵀ)
    M4   loop-specific (Q_w, M, Q_v) per boundary    M5   shared Q_w and M, loop-specific Q_v (shared decoder)
    M6   shared Q_v, loop-specific Q_w and M (shared encoder)
    gates (on top of M3): 'const' (c only), 'loop' (per-boundary c), 'tok' (A z + c, A ∈ R^{r×r})

M3 with a full core has exactly the function class of the raw untied pair z = Vᵀv, x = b + W z (W = Q_w M, V = Q_v);
the scale gauge (W→cW, V→V/c, and the general GL(r) gauge) is fixed by the orthonormal frames, so scale lives only in
M and cannot drift between encoder and decoder. All interface arithmetic is float32 (float64 inputs keep float64).
A general low-rank map is NOT an orthogonal projection; only M1 is.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from .linalg import orthonormalize

FAMILIES = ("M1", "M2g", "M2d", "M3a", "M3", "M4", "M5", "M6")
GATES = (None, "const", "loop", "tok")


@dataclass
class IfaceSpec:
    family: str
    r: int
    gate: str | None = None
    boundaries: tuple = (1, 2)
    d: int = 2048

    @property
    def tied(self):
        return self.family in ("M1", "M2g", "M2d")

    @property
    def core(self):
        return {"M1": "I", "M2g": "scalar", "M2d": "diag", "M3a": "I"}.get(self.family, "full")

    def enc_key(self, k):
        return f"V{k}" if self.family in ("M4", "M5") else ("U" if self.tied else "V")

    def dec_key(self, k):
        if self.tied:
            return "U"
        return f"W{k}" if self.family in ("M4", "M6") else "W"

    def core_key(self, k):
        return f"M{k}" if self.family in ("M4", "M6") else "M"

    def name(self):
        return f"{self.family}{'-' + self.gate if self.gate else ''}-r{self.r}"


class Interface(torch.nn.Module):
    def __init__(self, spec: IfaceSpec, U_enc: torch.Tensor, U_dec: torch.Tensor | None = None, core_init="eye",
                 dtype=torch.float32):
        """U_enc / U_dec: [d, r] initial frames (orthonormalised internally). core_init: 'eye' or 'zero'."""
        super().__init__()
        self.spec = spec
        s, r = spec, spec.r
        U_dec = U_enc if U_dec is None else U_dec
        frames = {}
        for k in s.boundaries:
            frames.setdefault(s.enc_key(k), U_enc)
            frames.setdefault(s.dec_key(k), U_dec)
        self.frames = torch.nn.ParameterDict({key: torch.nn.Parameter(v.detach().clone().to(dtype)) for key, v in frames.items()})
        cores = {}
        if s.core != "I":
            for k in s.boundaries:
                key = s.core_key(k)
                if key in cores:
                    continue
                if s.core == "scalar":
                    cores[key] = torch.ones(1, dtype=dtype) * (0.0 if core_init == "zero" else 1.0)
                elif s.core == "diag":
                    cores[key] = torch.ones(r, dtype=dtype) * (0.0 if core_init == "zero" else 1.0)
                else:
                    cores[key] = torch.zeros(r, r, dtype=dtype) if core_init == "zero" else torch.eye(r, dtype=dtype)
        self.cores = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in cores.items()})
        gates = {}
        if s.gate == "const":
            gates["c"] = torch.zeros(r, dtype=dtype)
        elif s.gate == "loop":
            for k in s.boundaries:
                gates[f"c{k}"] = torch.zeros(r, dtype=dtype)
        elif s.gate == "tok":
            gates["A"] = torch.zeros(r, r, dtype=dtype)
            gates["c"] = torch.zeros(r, dtype=dtype)
        self.gates = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in gates.items()})

    # ------------------------------------------------------------------ pieces
    def Q(self, key):
        return orthonormalize(self.frames[key])

    def core_matrix(self, k):
        """r×r core as a dense matrix (for statistics)."""
        s = self.spec
        if s.core == "I":
            return torch.eye(s.r, dtype=next(self.parameters()).dtype, device=next(self.parameters()).device)
        c = self.cores[s.core_key(k)]
        if s.core == "scalar":
            return c * torch.eye(s.r, dtype=c.dtype, device=c.device)
        if s.core == "diag":
            return torch.diag(c)
        return c

    def gate(self, z, k):
        g = self.spec.gate
        if g is None:
            return None
        if g == "const":
            pre = self.gates["c"].expand_as(z)
        elif g == "loop":
            pre = self.gates[f"c{k}"].expand_as(z)
        else:
            pre = z @ self.gates["A"].T + self.gates["c"]
        return 2.0 * torch.sigmoid(pre)

    def encode(self, v, k):
        return v @ self.Q(self.spec.enc_key(k)).to(v.dtype)

    def decode(self, z, k):
        s = self.spec
        g = self.gate(z, k)
        if g is not None:
            z = g.to(z.dtype) * z
        if s.core == "scalar":
            z = z * self.cores[s.core_key(k)].to(z.dtype)
        elif s.core == "diag":
            z = z * self.cores[s.core_key(k)].to(z.dtype)
        elif s.core == "full":
            z = z @ self.cores[s.core_key(k)].to(z.dtype).T
        return z @ self.Q(s.dec_key(k)).to(z.dtype).T

    def forward(self, v, k):
        z = self.encode(v, k)
        return self.decode(z, k), z

    # ------------------------------------------------------------------ bookkeeping
    def n_trainable(self):
        return int(sum(p.numel() for p in self.parameters()))

    def theoretical_dof(self):
        """Dimension of the map family {A_k} (not of the raw parameterisation; gauge symmetries removed).
        M1 = projector U Uᵀ (Grassmannian r(d−r)); M2g adds one scalar; M2d = symmetric rank-r (dr − r(r−1)/2);
        M3a = Q_w Q_vᵀ (two Stiefel frames modulo a shared rotation); M3 = all rank-r maps (2dr − r²);
        M4 = one M3 per boundary; M5/M6 = shared W (or V) with GL(r) gauge shared across boundaries."""
        s, d, r = self.spec, self.spec.d, self.spec.r
        stiefel = d * r - r * (r + 1) // 2
        nb = len(s.boundaries)
        base = {"M1": r * (d - r), "M2g": r * (d - r) + 1, "M2d": d * r - r * (r - 1) // 2,
                "M3a": 2 * stiefel - r * (r - 1) // 2, "M3": 2 * d * r - r * r, "M4": nb * (2 * d * r - r * r),
                "M5": d * r + nb * d * r - r * r, "M6": d * r + nb * d * r - r * r}[s.family]
        extra = {None: 0, "const": r, "loop": nb * r, "tok": r * r + r}[s.gate]
        return int(base + extra)

    def extra_flops_per_token(self):
        """Multiply-adds per token per boundary of the interface (encoder + core + decoder + gate)."""
        s, d, r = self.spec, self.spec.d, self.spec.r
        core = {"I": 0, "scalar": r, "diag": r, "full": r * r}[s.core]
        gate = {None: 0, "const": r, "loop": r, "tok": r * r + r}[s.gate]
        return 2 * d * r + core + gate

    @torch.no_grad()
    def stats(self):
        """Small-matrix statistics per boundary (never forms a d×d matrix). A = Q_w M Q_vᵀ = W Vᵀ."""
        out = {}
        for k in self.spec.boundaries:
            Qw = self.Q(self.spec.dec_key(k)).double()
            Qv = self.Q(self.spec.enc_key(k)).double()
            M = self.core_matrix(k).double()
            S = torch.linalg.svdvals(M)
            fro2 = float((M ** 2).sum())
            C = Qv.T @ Qw                                     # r×r
            trAA = float(torch.trace(M @ C @ M @ C))
            nonsym = math.sqrt(max(2 * fro2 - 2 * trAA, 0.0)) / max(math.sqrt(fro2), 1e-30)
            cosang = torch.linalg.svdvals(Qw.T @ Qv).clamp(0, 1)
            p = (S ** 2) / max(float((S ** 2).sum()), 1e-30)
            nz = p[p > 0]
            I = torch.eye(Qw.shape[1], dtype=torch.float64, device=Qw.device)
            rec = {"sv_max": float(S[0]), "sv_min": float(S[-1]), "sv_mean": float(S.mean()),
                   "fro": math.sqrt(fro2), "eff_rank_entropy": float(torch.exp(-(nz * nz.log()).sum())),
                   "stable_rank": float((S ** 2).sum() / max(float(S[0]) ** 2, 1e-30)),
                   # balanced factorisation W = Q_w A S^½, V = Q_v B S^½  =>  ‖W‖_F = ‖V‖_F = sqrt(Σ S)
                   "W_fro_balanced": float(S.sum().sqrt()), "V_fro_balanced": float(S.sum().sqrt()),
                   "enc_dec_cos_mean": float(cosang.mean()), "enc_dec_cos_min": float(cosang.min()),
                   "enc_dec_angle_max_deg": float(torch.rad2deg(torch.arccos(cosang.min()))),
                   "rel_nonsymmetry": nonsym,
                   "orth_err_w": float((Qw.T @ Qw - I).abs().max()), "orth_err_v": float((Qv.T @ Qv - I).abs().max())}
            out[k] = rec
        if self.spec.gate:
            out["gate_params_absmax"] = {k: float(v.abs().max()) for k, v in self.gates.items()}
        return out


# ------------------------------------------------------------------------------------------------ factory
def build_interface(spec: IfaceSpec, init: str, U_pca=None, U_m1=None, rand_seed=0, device="cuda"):
    """init: 'pca' (frames = U_pca, core = I), 'm1' (frames = trained M1 U, core = I), 'rand' (independent Haar frames,
    core = 0 for cores / M1: random U)."""
    from .linalg import haar_orthogonal
    from .common import seed_for

    r = spec.r
    if init == "pca":
        iface = Interface(spec, U_pca[:, :r])
    elif init == "m1":
        iface = Interface(spec, U_m1)
    elif init == "rand":
        Q1 = haar_orthogonal(spec.d, seed_for("iface-rand", spec.name(), rand_seed, "enc"))[:, :r]
        Q2 = haar_orthogonal(spec.d, seed_for("iface-rand", spec.name(), rand_seed, "dec"))[:, :r]
        if spec.tied:
            iface = Interface(spec, Q1)
        else:
            iface = Interface(spec, Q1, Q2, core_init="zero" if spec.core != "I" else "eye")
    else:
        raise ValueError(init)
    return iface.to(device)


def spec_from_name(name: str, d=2048) -> IfaceSpec:
    """'M3-r128', 'M3-tok-r128' -> IfaceSpec."""
    parts = name.split("-")
    fam = parts[0]
    gate = parts[1] if len(parts) == 3 else None
    r = int(parts[-1][1:])
    return IfaceSpec(fam, r, gate=gate, d=d)


def save_interface(path, iface: Interface, extra: dict | None = None):
    torch.save({"spec": iface.spec.__dict__, "state": {k: v.detach().cpu() for k, v in iface.state_dict().items()},
                **(extra or {})}, path)


def load_interface(path, device="cuda", which="state"):
    obj = torch.load(path, weights_only=False, map_location="cpu")
    sp = dict(obj["spec"])
    sp["boundaries"] = tuple(sp["boundaries"])
    spec = IfaceSpec(**sp)
    st = obj[which]
    # rebuild with the right parameter shapes, then load
    key0 = next(k for k in st if k.startswith("frames."))
    U0 = st[key0].float()
    iface = Interface(spec, U0)
    iface.load_state_dict({k: v.float() for k, v in st.items()})
    return iface.to(device), obj


# ------------------------------------------------------------------------------------------------ transitions
class IfaceTransition:
    """Policy transition applying a trained interface at boundary k: new = b + Dec(Enc(y − b)).
    kind='iface' (any non-'identity' kind counts as acting in Policy.acts)."""

    kind = "iface"

    def __init__(self, iface: Interface, k: int):
        self.iface = iface
        self.k = k

    def rank(self):
        return self.iface.spec.r

    @torch.no_grad()
    def __call__(self, x, y, aux):
        out_dtype = y.dtype
        Y = y.float() if y.dtype in (torch.bfloat16, torch.float16) else y
        b = aux["b"]
        B_ = b.float() if b.dtype in (torch.bfloat16, torch.float16) else b
        V = Y - B_
        rec, z = self.iface(V.to(self.iface.frames[next(iter(self.iface.frames))].dtype), self.k)
        rec = rec.to(V.dtype)
        new = B_ + rec
        m = aux.get("valid")
        w = m.unsqueeze(-1).float() if m is not None else 1.0
        diag = {"dyn_energy_total": float((V.square() * w).sum()),
                "recon_err": float(((new - Y).square() * w).sum())}
        return new.to(out_dtype), diag


def iface_policy(name, iface: Interface, boundaries=None):
    from .loops import Policy

    bnds = boundaries or iface.spec.boundaries
    return Policy(name, {k: IfaceTransition(iface, k) for k in bnds})
