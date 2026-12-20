"""Pilot v4 statistics (PILOT_V4_PLAN.md §9): document-clustered paired bootstrap on seed-averaged per-document NLL,
plus training-seed summaries reported separately (per-seed values, paired seed differences, mean / sd / t-interval,
direction counts) and TOST equivalence on relative PPL."""
from __future__ import annotations

import math

import numpy as np

from ..stats import boot_weights, ci
from .stats3 import dump, mean_nll

T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}       # two-sided 95 % t quantile for df = n - 1 (index = n)


def seedavg(perdocs):
    """perdocs: list of (nll_doc, ntok_doc) with identical documents. Returns (mean nll_doc over seeds, ntok_doc)."""
    nt = perdocs[0][1]
    for _, n in perdocs:
        assert np.array_equal(n, nt), "per-document token counts differ between runs (different eval data?)"
    return np.mean([p[0] for p in perdocs], 0), nt


def nll(p):
    return float(p[0].sum() / p[1].sum())


def compare(xs, ys, W, labels=None):
    """x vs y (x − y) where xs, ys are lists of per-seed (nll_doc, ntok_doc), paired by position (same seed).

    Bootstrap over documents on the seed-averaged per-document NLL (sampling uncertainty of the evaluation documents);
    training randomness from the per-seed paired differences (reported separately; n = 3 seeds is little evidence)."""
    X, nt = seedavg(xs)
    Y, _ = seedavg(ys)
    d_pt = mean_nll(X, nt) - mean_nll(Y, nt)
    d_bs = mean_nll(X, nt, W) - mean_nll(Y, nt, W)
    per = [nll(x) - nll(y) for x, y in zip(xs, ys)]
    n = len(per)
    m = float(np.mean(per))
    sd = float(np.std(per, ddof=1)) if n > 1 else None
    tci = (m - T975[n] * sd / math.sqrt(n), m + T975[n] * sd / math.sqrt(n)) if n in T975 and sd is not None else None
    return {"L_x": mean_nll(X, nt), "L_y": mean_nll(Y, nt), "dnll": d_pt, "dnll_ci": ci(d_bs), "dnll_ci90": ci(d_bs, 0.10),
            "rel_ppl": float(np.expm1(d_pt)), "rel_ppl_ci": ci(np.expm1(d_bs)), "rel_ppl_ci90": ci(np.expm1(d_bs), 0.10),
            "per_seed_dnll": per, "per_seed_rel_ppl": [float(np.expm1(p)) for p in per],
            "n_seeds": n, "n_x_better": int(sum(p < 0 for p in per)), "seed_mean_dnll": m, "seed_sd_dnll": sd,
            "seed_t95_dnll": tci, "labels": labels}


def tost(c, bound):
    """Equivalence on relative PPL: 90 % CI inside [−bound, +bound] and every per-seed estimate inside the bound."""
    lo, hi = c["rel_ppl_ci90"]
    ci_in = (lo > -bound) and (hi < bound)
    seeds_in = all(abs(r) < bound for r in c["per_seed_rel_ppl"])
    return {"bound": bound, "ci90": [lo, hi], "ci_inside": bool(ci_in), "all_seeds_inside": bool(seeds_in),
            "equivalent": bool(ci_in and seeds_in)}


__all__ = ["boot_weights", "ci", "seedavg", "nll", "compare", "tost", "dump"]
