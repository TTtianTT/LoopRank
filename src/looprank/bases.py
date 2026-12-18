"""Basis bank: every subspace used in Stages 2–5, built from calibration-set moments (never from dev/confirm).

Moment keys (scripts/stage1_moments.py):  h0..h4 states; d0..d3 updates (d_t = h_{t+1} − h_t); c2..c4 cumulative
dynamic states (h_t − h_1); u1..u3 unit-normalised updates; e2, e3 = h_t − h_0.
Pooled keys: dpool123, dpool12 (updates), cpool23, cpool234 (cumulative), hpool23 (states), epool23.
"""
from __future__ import annotations

import torch

from . import linalg as LA
from .common import CACHE, seed_for

POOLS = {"dpool123": ("d1", "d2", "d3"), "dpool12": ("d1", "d2"), "cpool23": ("c2", "c3"),
         "cpool234": ("c2", "c3", "c4"), "hpool23": ("h2", "h3"), "epool23": ("e2", "e3"), "upool123": ("u1", "u2", "u3")}


_T = ("0.0", "0.5", "1.0")
GRAD_POOLS = {"gclean12": ("g_k1_t1.0", "g_k2_t1.0"), "gmid12": ("g_k1_t0.5", "g_k2_t0.5"),
              "gstart12": ("g_k1_t0.0", "g_k2_t0.0"),
              "gmulti12": tuple(f"g_k{k}_t{t}" for k in (1, 2) for t in _T), "fisher12": ("f_k1", "f_k2"),
              "ngclean12": ("ng_k1_t1.0", "ng_k2_t1.0"), "ngmid12": ("ng_k1_t0.5", "ng_k2_t0.5"),
              "nfisher12": ("nf_k1", "nf_k2"),
              **{f"gmulti_k{k}": tuple(f"g_k{k}_t{t}" for t in _T) for k in (1, 2, 3)}}


class BasisBank:
    def __init__(self, calib="wt_calib", device="cuda", extra_moments: dict | None = None, pools=None):
        st = torch.load(CACHE / "moments" / f"{calib}.pt", weights_only=False)
        if extra_moments:
            st.update(extra_moments)
        self.states = st
        self.pools = POOLS if pools is None else pools
        self.device = device
        self._eig = {}
        self.calib = calib

    def moments(self, key) -> LA.Moments:
        if key in self.pools:
            m = LA.Moments.from_state(self.states[self.pools[key][0]])
            for k in self.pools[key][1:]:
                m.merge(LA.Moments.from_state(self.states[k]))
            return m
        return LA.Moments.from_state(self.states[key])

    def eig(self, key, centered=False):
        ck = (key, centered)
        if ck not in self._eig:
            m = self.moments(key)
            w, V = LA.eig_desc(m.cov() if centered else m.second_moment())
            self._eig[ck] = (w, V.float().to(self.device).contiguous(), m.mean.float().to(self.device))
        return self._eig[ck]

    def top(self, key, r, centered=False):
        return self.eig(key, centered)[1][:, :r]

    def bottom(self, key, r):
        V = self.eig(key)[1]
        return V[:, V.shape[1] - r:]

    def mean(self, key):
        return self.eig(key)[2]

    def alpha(self, key, r):
        """sqrt of the calibration energy fraction kept by the top-r uncentred basis (fixed energy-matched scalar)."""
        w = self.eig(key)[0]
        return float(torch.sqrt(w[:r].sum() / w.sum()))

    def energy_curve(self, key, centered=False):
        w = self.eig(key, centered)[0]
        return (torch.cumsum(w, 0) / w.sum()).cpu().numpy()


_RAND = {}


def random_basis(seed: int, r: int, d: int = 2048, device="cuda"):
    """Nested Haar-random basis: the first r columns of one Haar orthogonal matrix per seed."""
    if (seed, d) not in _RAND:
        _RAND[(seed, d)] = LA.haar_orthogonal(d, seed_for("haar", seed), device=device)
    return _RAND[(seed, d)][:, :r]
