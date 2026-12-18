"""Summarise a sweep directory (CPU): paired document-cluster bootstrap for every config vs full / static.

  scripts/slurm/submit.sh --cpu --name an-sweep --time 00:20:00 -- scripts/analyze_sweep.py results/pilot_v1/explore/sweep_wt_dev
Writes <dir>/summary.csv (one row per config) and <dir>/summary_seedagg.csv (random seeds aggregated).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank import stats as ST  # noqa: E402


def parse(cfg):
    p = cfg.split("|")
    out = {"family": p[0], "method": p[1], "pos": p[2] if len(p) > 2 else "", "rank": np.nan, "seed": np.nan}
    for x in p[3:]:
        if x.startswith("r"):
            out["rank"] = int(x[1:])
        if x.startswith("s"):
            out["seed"] = int(x[1:])
    if p[0] == "BASE":
        out["rank"] = {"full": 2048, "static": 0}.get(p[1], np.nan)
    return out


STATIC_COL = "S4|static|b12|r0"   # explicit rank-0 bottleneck = static-only (bit-identical, MODEL_AUDIT F)


def load_per_doc(d: Path):
    """Per-doc sums; merges sibling sweeps on the same set listed in <d>/merge.txt (identical BASE rows checked)."""
    df = pd.read_parquet(d / "per_doc.parquet")
    mf = d / "merge.txt"
    if mf.exists():
        for other in mf.read_text().split():
            o = pd.read_parquet(Path(other) / "per_doc.parquet")
            a = df[df.cfg == "BASE|full"].set_index("doc").nll
            b = o[o.cfg == "BASE|full"].set_index("doc").nll
            assert float((a - b.loc[a.index]).abs().max()) < 1e-6, "BASE|full differs between merged sweeps"
            o = o[~o.cfg.isin(df.cfg.unique())]
            df = pd.concat([df, o], ignore_index=True)
    return df


def summarize_dir(d: Path, B=ST.B_DEFAULT):
    df = load_per_doc(d)
    dg = pd.read_parquet(d / "diag.parquet") if (d / "diag.parquet").exists() else None
    mf = d / "merge.txt"
    if dg is not None and mf.exists():
        for other in mf.read_text().split():
            o = pd.read_parquet(Path(other) / "diag.parquet")
            dg = pd.concat([dg, o[~o.index.isin(dg.index)]])
    docs = sorted(df.doc.unique())
    piv = {m: df.pivot(index="doc", columns="cfg", values=m).loc[docs] for m in ("n_tok", "nll", "kl", "top1", "top5", "correct")}
    ntok = piv["n_tok"]["BASE|full"].values
    full = piv["nll"]["BASE|full"].values
    # BASE|static of the first sweep (before the fix in sweep.py) was missing static_only=True and equals full;
    # the explicit static-only reference is the rank-0 bottleneck, which is bit-identical to static-only.
    scol = STATIC_COL if STATIC_COL in piv["nll"].columns else "BASE|static"
    static = piv["nll"][scol].values
    assert float(np.abs(static - full).max()) > 0, "static reference equals full"
    W = ST.boot_weights(len(docs), B=B)
    rows = []
    for cfg in piv["nll"].columns:
        if cfg == "BASE|static" and scol != "BASE|static":
            continue
        r = ST.lm_compare(ntok, full, static, piv["nll"][cfg].values, W=W, kl=piv["kl"][cfg].values)
        rec = {"cfg": cfg, **parse(cfg), **{k: v for k, v in r.items()}, "top1": piv["top1"][cfg].sum() / ntok.sum(),
               "top5": piv["top5"][cfg].sum() / ntok.sum(), "acc": piv["correct"][cfg].sum() / ntok.sum(),
               "n_docs": len(docs), "n_tok": int(ntok.sum())}
        if dg is not None and cfg in dg.index:
            g = dg.loc[cfg]
            n = g.get("n_real", np.nan)
            for k in (1, 2, 3):
                if f"e_tot_b{k}" in g and g[f"e_tot_b{k}"] > 0:
                    rec[f"upd_energy_kept_b{k}"] = g[f"e_kept_b{k}"] / g[f"e_tot_b{k}"]
                if f"dyn_energy_total_b{k}" in g and g.get(f"dyn_energy_total_b{k}", 0) > 0:
                    rec[f"dyn_energy_kept_b{k}"] = g[f"dyn_energy_kept_b{k}"] / g[f"dyn_energy_total_b{k}"]
                if f"upd_norm_b{k}" in g and not np.isnan(g[f"upd_norm_b{k}"]):
                    rec[f"upd_norm_b{k}"] = g[f"upd_norm_b{k}"] / n
            for t in (2, 3, 4):
                if f"state_err_h{t}" in g and not np.isnan(g[f"state_err_h{t}"]):
                    rec[f"state_err_h{t}"] = g[f"state_err_h{t}"] / n
                if f"state_norm_h{t}" in g and not np.isnan(g[f"state_norm_h{t}"]):
                    rec[f"state_norm_h{t}"] = g[f"state_norm_h{t}"] / n
            rec["body_calls"] = g.get("body_calls", np.nan)
        rows.append(rec)
    s = pd.DataFrame(rows).sort_values(["family", "method", "pos", "rank", "seed"])
    s.to_csv(d / "summary.csv", index=False)
    # seed aggregation (random bases): data CI from seed 0; seed variability reported separately
    num = ["dnll", "rel_ppl", "R", "kl", "top1"]
    agg = []
    for (fam, m, pos, rk), g in s[s.seed.notna()].groupby(["family", "method", "pos", "rank"]):
        rec = {"family": fam, "method": m, "pos": pos, "rank": rk, "n_seeds": len(g)}
        for c in num:
            rec[f"{c}_mean"] = g[c].mean()
            rec[f"{c}_seed_sd"] = g[c].std(ddof=1) if len(g) > 1 else np.nan
            rec[f"{c}_seed_min"] = g[c].min()
            rec[f"{c}_seed_max"] = g[c].max()
        s0 = g[g.seed == 0]
        if len(s0):
            rec["dnll_lo_seed0"] = float(s0.dnll_lo.iloc[0])
            rec["dnll_hi_seed0"] = float(s0.dnll_hi.iloc[0])
        agg.append(rec)
    pd.DataFrame(agg).to_csv(d / "summary_seedagg.csv", index=False)
    return s


if __name__ == "__main__":
    for p in sys.argv[1:]:
        s = summarize_dir(Path(p))
        print(p, len(s), "configs")
