"""Pilot v2 analysis helpers: per-document sum tables, seed averaging, paired bootstrap statistics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import stats as ST


class Sweep:
    """Per-(cfg, doc) sums of one or more sweeps on the same sequence set, aligned by document."""

    def __init__(self, frames, diags=None):
        df = pd.concat(frames, ignore_index=True)
        df = df.groupby(["cfg", "doc"], as_index=False).first()      # identical cfg in two sweeps: keep the first
        self.df = df
        self.docs = sorted(df.doc.unique())
        self.piv = {m: df.pivot(index="doc", columns="cfg", values=m).reindex(self.docs)
                    for m in ("nll", "kl", "top1", "n_tok")}
        self.ntok = self.piv["n_tok"].iloc[:, 0].values
        self.W = ST.boot_weights(len(self.docs))
        self.diag = pd.concat(diags) if diags else None
        if self.diag is not None:
            self.diag = self.diag[~self.diag.index.duplicated()]

    def has(self, c):
        return c in self.piv["nll"].columns

    def sums(self, cfgs, metric="nll"):
        """Per-doc sums; a list of cfgs (e.g. seeds) is averaged per document."""
        if isinstance(cfgs, str):
            cfgs = [cfgs]
        cfgs = [c for c in cfgs if self.has(c)]
        if not cfgs:
            return None
        return self.piv[metric][cfgs].mean(axis=1).values

    def mean(self, cfgs, metric="nll"):
        s = self.sums(cfgs, metric)
        return None if s is None else float(s.sum() / self.ntok.sum())

    def diff(self, a, b, metric="nll"):
        """Token-weighted mean(a) − mean(b) with paired document bootstrap."""
        return ST.paired_diff(self.ntok, self.sums(a, metric), self.sums(b, metric), self.W)

    def lm(self, comp, full="BASE|full4", static="BASE|static"):
        return ST.lm_compare(self.ntok, self.sums(full), self.sums(static), self.sums(comp), self.W,
                             kl=self.sums(comp, "kl"))

    def interaction(self, l11, l10, l01, l00="BASE|full4"):
        """I = L11 − L10 − L01 + L00 (token-mean scale) with CI; ratio (L11−L00)/((L10−L00)+(L01−L00)) with CI."""
        s = {k: self.sums(v) for k, v in (("11", l11), ("10", l10), ("01", l01), ("00", l00))}
        if any(v is None for v in s.values()):
            return None
        Iv = s["11"] - s["10"] - s["01"] + s["00"]
        I = ST.paired_diff(self.ntok, Iv, np.zeros_like(Iv), self.W)
        rat = ST.ratio_of_diffs(self.ntok, s["11"], s["00"], s["10"] + s["01"], 2 * s["00"], self.W)
        single = ST.paired_diff(self.ntok, s["10"] + s["01"], 2 * s["00"], self.W)
        joint = ST.paired_diff(self.ntok, s["11"], s["00"], self.W)
        return {"I": I["diff"], "I_lo": I["lo"], "I_hi": I["hi"], "ratio": rat["ratio"], "ratio_lo": rat["lo"],
                "ratio_hi": rat["hi"], "sum_single": single["diff"], "joint": joint["diff"]}

    def interaction_diff(self, m, c, l00="BASE|full4"):
        """(I_m − I_c) with CI; m and c are (l11, l10, l01) tuples."""
        f = lambda t: self.sums(t[0]) - self.sums(t[1]) - self.sums(t[2]) + self.sums(l00)  # noqa: E731
        a, b = f(m), f(c)
        return ST.paired_diff(self.ntok, a, b, self.W)

    def dmean(self, cfg, key):
        """Mean per real token of a diagnostic sum (e.g. 'a_b1')."""
        if self.diag is None or cfg not in self.diag.index or key not in self.diag.columns:
            return None
        return float(self.diag.loc[cfg, key] / self.diag.loc[cfg, "n_real"])


def load_sweep(path):
    from pathlib import Path

    p = Path(path)
    df = pd.read_parquet(p / "per_doc.parquet")
    dg = pd.read_parquet(p / "diag.parquet") if (p / "diag.parquet").exists() else None
    return df, dg
