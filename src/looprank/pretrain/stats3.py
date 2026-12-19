"""Pilot v3 statistics (PILOT_V3_PLAN.md §13): token-weighted, document-clustered, paired bootstrap; seed summaries."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..stats import boot_weights, ci

ROOT = Path(__file__).resolve().parents[3]
RES3 = ROOT / "results" / "pilot_v3"


def load_perdoc(stage, name, set_="dev3", tag="final"):
    p = RES3 / stage / name / f"perdoc_{set_}_{tag}.npz"
    z = np.load(p)
    return z["nll_doc"], z["ntok_doc"]


def mean_nll(nll, ntok, W=None):
    if W is None:
        return float(nll.sum() / ntok.sum())
    return (W @ nll) / (W @ ntok)


def paired(nll_ref, nll_x, ntok, W):
    """x vs ref: ΔNLL = L_x − L_ref and relPPL = exp(ΔNLL) − 1 with percentile CIs (95 % and 90 %)."""
    d_pt = mean_nll(nll_x, ntok) - mean_nll(nll_ref, ntok)
    d_bs = mean_nll(nll_x, ntok, W) - mean_nll(nll_ref, ntok, W)
    return {"dnll": d_pt, "dnll_ci": ci(d_bs), "dnll_ci90": ci(d_bs, 0.10),
            "rel_ppl": float(np.expm1(d_pt)), "rel_ppl_ci": ci(np.expm1(d_bs)), "rel_ppl_ci90": ci(np.expm1(d_bs), 0.10),
            "p_le_0": float((d_bs <= 0).mean())}


def residual_reduction(nll4, nll_p, nll_r, ntok, W):
    """1 − (L_r − L4)/(L_p − L4): reduction of the residual loss of joint (r) vs post-hoc (p)."""
    def f(Wm):
        L4, Lp, Lr = (mean_nll(n, ntok, Wm) for n in (nll4, nll_p, nll_r))
        return 1 - (Lr - L4) / (Lp - L4)
    pt = f(None)
    with np.errstate(divide="ignore", invalid="ignore"):
        bs = f(W)
    return {"value": float(pt), "ci": ci(bs)}


def r_depth(nll4, nll3, nll_r, ntok, W):
    def f(Wm):
        L4, L3, Lr = (mean_nll(n, ntok, Wm) for n in (nll4, nll3, nll_r))
        return (L3 - Lr) / (L3 - L4), L3 - L4
    (pt, den) = f(None)
    with np.errstate(divide="ignore", invalid="ignore"):
        bs, den_bs = f(W)
    den_ci = ci(den_bs)
    return {"value": float(pt), "ci": ci(bs), "denominator": float(den), "denominator_ci": den_ci,
            "interpretable": bool(den_ci[0] > 0)}


def seed_table(vals: dict):
    """vals: seed -> value. Returns per-seed, mean, sd, n."""
    v = np.array([vals[k] for k in sorted(vals)], float)
    return {"per_seed": {int(k): float(vals[k]) for k in sorted(vals)}, "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)) if len(v) > 1 else None, "n": len(v)}


def dump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, tuple):
            return list(o)
        raise TypeError(type(o))
    Path(path).write_text(json.dumps(obj, indent=1, default=conv))


__all__ = ["boot_weights", "ci", "load_perdoc", "mean_nll", "paired", "residual_reduction", "r_depth", "seed_table", "dump"]
