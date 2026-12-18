"""Paired cluster bootstrap (documents / questions are the resampling unit) and derived LM statistics."""
from __future__ import annotations

import math

import numpy as np

from .common import MASTER_SEED

B_DEFAULT = 2000
D_MIN = 0.02          # nats/token: minimum recurrent benefit for a valid retention ratio (PILOT_V1_PLAN §10)


def boot_weights(n_clusters: int, B: int = B_DEFAULT, seed: int = MASTER_SEED):
    """[B, n] multinomial resampling counts (each row resamples n clusters with replacement)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(B, n_clusters))
    W = np.zeros((B, n_clusters), dtype=np.float64)
    np.add.at(W, (np.repeat(np.arange(B), n_clusters), idx.ravel()), 1.0)
    return W


def ci(arr, alpha=0.05):
    arr = np.asarray(arr, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (float("nan"), float("nan"))
    return (float(np.quantile(arr, alpha / 2)), float(np.quantile(arr, 1 - alpha / 2)))


def lm_compare(ntok, nll_full, nll_static, nll_comp, W=None, kl=None):
    """All per-cluster arrays are *sums* over the cluster's valid tokens (aligned by cluster).

    Returns point estimates + percentile CIs for: ΔNLL (comp − full), relative PPL increase, recurrent benefit
    D = NLL_static − NLL_full, numerator N = NLL_static − NLL_comp, retention R = N / D, and KL if given.
    Token-weighted means are recomputed inside every bootstrap replicate (ratio of resampled sums).
    """
    ntok = np.asarray(ntok, np.float64)
    if W is None:
        W = boot_weights(len(ntok))
    one = np.ones((1, len(ntok)))

    def stat(Wm):
        nt = Wm @ ntok
        f = (Wm @ nll_full) / nt
        s = (Wm @ nll_static) / nt
        c = (Wm @ nll_comp) / nt
        out = {"nll_full": f, "nll_static": s, "nll_comp": c, "dnll": c - f, "rel_ppl": np.exp(c - f) - 1,
               "D": s - f, "N": s - c}
        with np.errstate(divide="ignore", invalid="ignore"):
            out["R"] = (s - c) / (s - f)
        if kl is not None:
            out["kl"] = (Wm @ kl) / nt
        return out

    pt = {k: float(v[0]) for k, v in stat(one).items()}
    bs = stat(W)
    res = {}
    for k, v in pt.items():
        lo, hi = ci(bs[k])
        res[k] = v
        res[k + "_lo"] = lo
        res[k + "_hi"] = hi
    res["D_valid"] = bool(res["D_lo"] > 0 and res["D"] >= D_MIN)
    res["R_status"] = "OK" if res["D_valid"] else "INCONCLUSIVE"
    return res


def paired_diff(ntok, a, b, W=None):
    """Token-weighted mean(a) − mean(b) with paired cluster bootstrap CI (a, b per-cluster sums)."""
    ntok = np.asarray(ntok, np.float64)
    if W is None:
        W = boot_weights(len(ntok))
    pt = (np.sum(a) - np.sum(b)) / np.sum(ntok)
    bs = (W @ (np.asarray(a) - np.asarray(b))) / (W @ ntok)
    lo, hi = ci(bs)
    return {"diff": float(pt), "lo": lo, "hi": hi}


def ratio_of_diffs(ntok, num_a, num_b, den_a, den_b, W=None):
    """(Σnum_a − Σnum_b)/(Σden_a − Σden_b) with cluster bootstrap CI (e.g. super-additivity ratios)."""
    if W is None:
        W = boot_weights(len(ntok))
    na, nb, da, db = (np.asarray(x, np.float64) for x in (num_a, num_b, den_a, den_b))
    pt = (na.sum() - nb.sum()) / (da.sum() - db.sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        bs = (W @ (na - nb)) / (W @ (da - db))
    lo, hi = ci(bs)
    return {"ratio": float(pt), "lo": lo, "hi": hi}


def acc_paired(correct_a, correct_b, W=None, seed=MASTER_SEED):
    """Accuracy difference (a − b) in percentage points with item-level paired bootstrap."""
    a = np.asarray(correct_a, np.float64)
    b = np.asarray(correct_b, np.float64)
    if W is None:
        W = boot_weights(len(a), seed=seed)
    n = len(a)
    pt = 100 * (a.mean() - b.mean())
    bs = 100 * (W @ (a - b)) / n
    lo, hi = ci(bs)
    return {"acc_a": 100 * a.mean(), "acc_b": 100 * b.mean(), "diff_pp": float(pt), "lo": lo, "hi": hi, "n": n}


def rel_ppl_from_dnll(d):
    return math.exp(d) - 1
