"""Pilot v5 statistics (PILOT_V5_PLAN.md §12): stats4.compare plus a two-sided bootstrap p value, Holm correction and
helpers to load per-document NLL of v5 runs and of reused v3 / v4 checkpoints evaluated with the v5 code."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..stats import boot_weights, ci
from .stats3 import dump, mean_nll
from .stats4 import compare, seedavg, tost

ROOT = Path(__file__).resolve().parents[3]
RES5 = ROOT / "results" / "pilot_v5"
REUSE_DIR = {"1b": "reuse_1b", "3b": "reuse_3b", "screen": "reuse_screen"}


def perdoc(path):
    z = np.load(path)
    return z["nll_doc"], z["ntok_doc"]


def run_perdoc(stage, name, set_, tag="final", reuse=None):
    """v5 run: results/pilot_v5/<stage>/<name>/perdoc_<set>_<tag>.npz (written during training or by v5_eval);
    reused checkpoint: results/pilot_v5/<reuse dir>/<pv>-<stage>-<name>/perdoc_<set>_<tag>.npz."""
    if reuse is not None:
        return perdoc(RES5 / reuse / name / f"perdoc_{set_}_{tag}.npz")
    return perdoc(RES5 / stage / name / f"perdoc_{set_}_{tag}.npz")


def compare_p(xs, ys, W):
    """stats4.compare + two-sided bootstrap p = 2 min(P(Δ ≤ 0), P(Δ ≥ 0)) on the seed-averaged document bootstrap."""
    c = compare(xs, ys, W)
    X, nt = seedavg(xs)
    Y, _ = seedavg(ys)
    d_bs = mean_nll(X, nt, W) - mean_nll(Y, nt, W)
    c["p_two_sided"] = float(min(1.0, 2 * min((d_bs <= 0).mean(), (d_bs >= 0).mean())))
    return c


def holm(ps: dict):
    """Holm–Bonferroni adjusted p values for a family {name: p}."""
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m = len(items)
    out, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def decide_A(c, bound=0.003, bound2=0.005):
    """Decision A-style verdict for x vs y (x = S256 side): relPPL ≤ −bound with CI upper < 0, all seeds same direction
    (and the caller checks cross-corpus); TOST equivalence at ±bound (primary) and ±bound2."""
    strong = (c["rel_ppl"] <= -bound and c["rel_ppl_ci"][1] < 0 and c["n_x_better"] == c["n_seeds"])
    worse = (c["rel_ppl"] >= bound and c["rel_ppl_ci"][0] > 0)
    t1, t2 = tost(c, bound), tost(c, bound2)
    if strong:
        v = "x_better_strong"
    elif t1["equivalent"]:
        v = "equivalent"
    elif worse:
        v = "y_better"
    else:
        v = "inconclusive"
    return {"verdict": v, "tost_primary": t1, "tost_secondary": t2}


__all__ = ["boot_weights", "ci", "compare", "compare_p", "decide_A", "dump", "holm", "perdoc", "run_perdoc", "seedavg",
           "tost"]
