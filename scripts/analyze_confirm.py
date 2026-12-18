"""Stage 5 analysis (CPU): summaries of the confirmation runs and evaluation of pre-registered decision rules A–G
(PILOT_V1_PLAN §10) on the primary confirmation set C (wt_confirm); C4-C is reported alongside.

  scripts/slurm/submit.sh --cpu --name an-confirm --time 00:20:00 -- scripts/analyze_confirm.py
Writes results/pilot_v1/confirm/{lm_*/summary.csv, mc_summary.csv, decisions.json, decisions.md}.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_sweep import summarize_dir  # noqa: E402
from looprank import stats as ST  # noqa: E402
from looprank.common import RES, ROOT, write_json  # noqa: E402
from looprank.freeze import verify_frozen  # noqa: E402

OUT = RES / "confirm"
LN102, LN105 = math.log(1.02), math.log(1.05)


def per_doc(d):
    df = pd.read_parquet(d / "per_doc.parquet")
    docs = sorted(df.doc.unique())
    piv = {m: df.pivot(index="doc", columns="cfg", values=m).loc[docs] for m in ("n_tok", "nll")}
    return piv["n_tok"]["BASE|full"].values, piv["nll"], ST.boot_weights(len(docs))


def grade(row, rel_max, r_min):
    """'confirmed' (CI), 'point' (point estimate only), or 'no'."""
    lnmax = math.log(1 + rel_max)
    if not row["D_valid"]:
        return "INCONCLUSIVE"
    if row["dnll_hi"] <= lnmax and row["R_lo"] >= r_min:
        return "confirmed"
    if row["dnll"] <= lnmax and row["R"] >= r_min:
        return "point"
    return "no"


def mc_tables(cfg):
    recs, items = [], {}
    for task in cfg["mc_tasks"]:
        p = OUT / f"mc_{task}" / "per_item.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        # item ids are not unique in every source (e.g. HellaSwag 'ind'); rows are written in the same item order for
        # every policy, so the within-policy position is the item key
        df["item"] = df.groupby("policy").cumcount()
        items[task] = df
        W = ST.boot_weights(df.item.nunique())
        assert (df.groupby("policy").size() == df.item.nunique()).all()
        piv = {m: df.pivot(index="item", columns="policy", values=m) for m in ("acc", "acc_norm")}
        for m in ("acc_norm", "acc"):
            full = piv[m]["BASE|full"].values
            static = piv[m]["BASE|static"].values
            fs = ST.acc_paired(full, static, W=W)
            for pol in piv[m].columns:
                c = piv[m][pol].values
                d = ST.acc_paired(full, c, W=W)           # drop = full − comp (pp)
                bs_n = (W @ (c - static)) / len(c)
                bs_d = (W @ (full - static)) / len(c)
                with np.errstate(divide="ignore", invalid="ignore"):
                    rr = bs_n / bs_d
                Rm = (c.mean() - static.mean()) / (full.mean() - static.mean()) if full.mean() != static.mean() else np.nan
                recs.append({"task": task, "metric": m, "policy": pol, "n": len(c), "acc": 100 * c.mean(),
                             "drop_pp": d["diff_pp"], "drop_lo": d["lo"], "drop_hi": d["hi"],
                             "full_minus_static_pp": fs["diff_pp"], "fs_lo": fs["lo"], "fs_hi": fs["hi"],
                             "benefit_reliable": bool(fs["lo"] > 0), "R_mc": Rm, "R_mc_lo": ST.ci(rr)[0], "R_mc_hi": ST.ci(rr)[1]})
    return pd.DataFrame(recs), items


def macro_drop(items, pol, metric="acc_norm"):
    """Macro-average (over tasks) drop full − pol in pp; tasks bootstrapped independently (item clusters)."""
    pts, bss = [], []
    for task, df in items.items():
        piv = df.pivot(index="item", columns="policy", values=metric)
        if pol not in piv.columns:
            return None
        W = ST.boot_weights(len(piv))
        diff = piv["BASE|full"].values - piv[pol].values
        pts.append(100 * diff.mean())
        bss.append(100 * (W @ diff) / len(diff))
    if not pts:
        return None
    pt = float(np.mean(pts))
    bs = np.mean(np.stack(bss), 0)
    lo, hi = ST.ci(bs)
    return {"drop_pp": pt, "lo": lo, "hi": hi, "tasks": list(items)}


def main():
    fz = verify_frozen(ROOT / "configs" / "pilot_v1_confirm.json", require_clean=False)
    cfg = fz["config"]
    sums = {}
    for name in cfg["lm_sets"]:
        d = OUT / f"lm_{name}"
        if (d / "per_doc.parquet").exists():
            sums[name] = summarize_dir(d)
    mc, items = mc_tables(cfg)
    if len(mc):
        mc.to_csv(OUT / "mc_summary.csv", index=False)
    S = sums["wt_confirm"].set_index("cfg")
    dec = {"primary_set": "wt_confirm", "D": {k: float(S.loc["BASE|full", k]) for k in ("D", "D_lo", "D_hi")},
           "D_valid": bool(S.loc["BASE|full", "D_valid"])}
    sel = cfg["dev_selection"]
    bf = sel["best_functional"]
    learned_by_rank = {int(k): v[0] for k, v in sel["learned_by_rank"].items()}

    def bn_rows(rmax):
        rows = []
        for cfgname, row in S.iterrows():
            if row.family != "S4" or row.pos != "b12" or not (row["rank"] <= rmax) or row.method in ("shuffle", "noanchor", "static"):
                continue
            if row.method == "bn_rand":
                continue
            rows.append((cfgname, row))
        return rows

    # A / B
    for key, rmax, rel, rmin, mcmax in (("A_strong_go", 128, 0.02, 0.90, 1.0), ("B_go", 256, 0.05, 0.80, 2.0)):
        cands = []
        for cfgname, row in bn_rows(rmax):
            g = grade(row, rel, rmin)
            md = macro_drop(items, cfgname) if items else None
            mc_ok = None if md is None else ("confirmed" if md["hi"] <= mcmax else ("point" if md["drop_pp"] <= mcmax else "no"))
            cands.append({"cfg": cfgname, "rank": int(row["rank"]), "dnll": row.dnll, "dnll_hi": row.dnll_hi,
                          "rel_ppl": row.rel_ppl, "R": row.R, "R_lo": row.R_lo, "lm_grade": g, "mc_macro_drop": md, "mc_grade": mc_ok})
        lm_hits = [c for c in cands if c["lm_grade"] in ("confirmed", "point")]
        status = "holds (confirmed)" if any(c["lm_grade"] == "confirmed" and c["mc_grade"] in ("confirmed", "point", None) for c in cands) \
            else ("point estimate only (not confirmed)" if lm_hits else "does not hold")
        if any(c["lm_grade"] == "confirmed" for c in cands) and not any(c["mc_grade"] == "confirmed" for c in lm_hits):
            status += "; downstream provisional" if lm_hits else ""
        best = min(cands, key=lambda c: c["dnll"]) if cands else None
        dec[key] = {"status": status, "n_candidates": len(cands), "lm_hits": lm_hits, "best_candidate": best,
                    "criterion": f"r<={rmax}, relPPL<={rel:.0%}, R>={rmin}, macro MC drop<={mcmax}pp"}
    # C functional / learned vs PCA (cpca, the pre-registered main PCA dynamic state) at the same rank
    ntok, nll, W = per_doc(OUT / "lm_wt_confirm")
    full = nll["BASE|full"].values
    cres = []
    for r in cfg["confirm_ranks"]:
        pca = f"S4|bn_cpca|b12|r{r}"
        for alt in [f"S4|{bf}|b12|r{r}"] + ([f"S4|{learned_by_rank[r]}|b12|r{r}"] if r in learned_by_rank else []):
            if alt not in nll.columns:
                continue
            pd_ = ST.paired_diff(ntok, nll[pca].values, nll[alt].values, W=W)     # >0: alt better
            dp, da = S.loc[pca, "dnll"], S.loc[alt, "dnll"]
            relred = (dp - da) / dp if dp > 0 else np.nan
            cres.append({"rank": r, "pca": pca, "alt": alt, "nll_gain": pd_["diff"], "lo": pd_["lo"], "hi": pd_["hi"],
                         "dnll_pca": dp, "dnll_alt": da, "rel_reduction": relred,
                         "holds": bool(pd_["lo"] > 0 and relred >= 0.20)})
    # all learned files at their own rank (P0 and extended)
    for f in cfg["learned_files"]:
        m = f[:-3]
        r = int(m.split("_r")[1].split("_")[0])
        alt, pca = f"S4|{m}|b12|r{r}", f"S4|bn_cpca|b12|r{r}"
        if alt in nll.columns and pca in nll.columns and not any(c["alt"] == alt for c in cres):
            pd_ = ST.paired_diff(ntok, nll[pca].values, nll[alt].values, W=W)
            dp, da = S.loc[pca, "dnll"], S.loc[alt, "dnll"]
            cres.append({"rank": r, "pca": pca, "alt": alt, "nll_gain": pd_["diff"], "lo": pd_["lo"], "hi": pd_["hi"],
                         "dnll_pca": dp, "dnll_alt": da, "rel_reduction": (dp - da) / dp,
                         "holds": bool(pd_["lo"] > 0 and (dp - da) / dp >= 0.20), "note": "not dev-selected"})
    dec["C_functional_low_rank"] = {"status": "holds" if any(c["holds"] and c.get("note") is None for c in cres) else "does not hold",
                                    "comparisons": cres}
    # D shared vs loop-specific (cumulative-state PCA)
    dres = []
    for r in (64, 128, 256):
        sh, ls = f"S4|bn_cpca|b12|r{r}", f"S4|bn_cpca_ls|b12|r{r}"
        if sh in nll.columns and ls in nll.columns:
            p1 = ST.paired_diff(ntok, nll[sh].values, nll[ls].values, W=W)     # shared − loop-specific
            dls = S.loc[ls, "dnll"]
            ok = abs(p1["diff"]) <= 0.01 or abs(p1["diff"]) / max(dls, 1e-9) <= 0.10
            rec = {"rank": r, "same_rank_diff": p1, "dnll_shared": S.loc[sh, "dnll"], "dnll_ls": dls, "shared_sufficient": bool(ok)}
            sh2 = f"S4|bn_cpca|b12|r{2 * r}"
            if sh2 in nll.columns:
                rec["matched_params_diff_shared2r_minus_ls_r"] = ST.paired_diff(ntok, nll[sh2].values, nll[ls].values, W=W)
            dres.append(rec)
    dec["D_shared_subspace"] = {"status": "holds" if dres and all(x["shared_sufficient"] for x in dres) else
                                ("partially" if any(x["shared_sufficient"] for x in dres) else "does not hold"), "comparisons": dres}
    # E accumulated error (Stage-2 loop-specific Delta PCA, closed loop)
    eres = []
    for r in sorted(set(cfg["confirm_ranks"]) | {1024}):
        n1, n2, n12 = (f"S2|dpca|{p}|r{r}" for p in ("b1", "b2", "b12"))
        if not all(x in nll.columns for x in (n1, n2, n12)):
            continue
        single_ok = S.loc[n1, "rel_ppl"] <= 0.02 and S.loc[n2, "rel_ppl"] <= 0.02
        rt = ST.ratio_of_diffs(ntok, nll[n12].values, full, nll[n1].values + nll[n2].values, 2 * full, W=W)
        eres.append({"rank": r, "rel_ppl_b1": S.loc[n1, "rel_ppl"], "rel_ppl_b2": S.loc[n2, "rel_ppl"],
                     "dnll_b1": S.loc[n1, "dnll"], "dnll_b2": S.loc[n2, "dnll"], "dnll_b12": S.loc[n12, "dnll"],
                     "ratio": rt, "single_rel_ppl_le_2pct": bool(single_ok),
                     "holds": bool(single_ok and rt["ratio"] > 1.5 and rt["lo"] > 1)})
    tested = [x for x in eres if x["single_rel_ppl_le_2pct"]]
    dec["E_accumulated_error"] = {"status": ("holds" if any(x["holds"] for x in tested) else "does not hold") if tested
                                  else "not testable (no rank with both single-boundary relPPL <= 2%)", "comparisons": eres}
    # F weak frozen compressibility at r512
    c512 = [(n, row) for n, row in S.iterrows() if row.family == "S4" and row.pos == "b12" and row["rank"] == 512
            and row.method not in ("bn_rand", "shuffle", "noanchor")]
    if c512:
        bn, brow = min(c512, key=lambda x: x[1].dnll)
        dec["F_weak_frozen_compressibility"] = {"best_at_512": bn, "rel_ppl": brow.rel_ppl, "rel_ppl_lo": brow.rel_ppl_lo,
                                                "R": brow.R, "R_hi": brow.R_hi,
                                                "status": "holds" if (brow.rel_ppl > 0.05 or brow.R < 0.80) else "does not hold",
                                                "ci_supported": bool(brow.rel_ppl_lo > 0.05 or brow.R_hi < 0.80)}
    dec["G_inconclusive"] = {"status": "holds" if not dec["D_valid"] else "does not hold",
                             "note": "R is interpretable only if D is valid"}
    # second corpus summary of the same rules (LM part only)
    if "c4_confirm" in sums:
        S2 = sums["c4_confirm"].set_index("cfg")
        dec["c4_confirm_D"] = {k: float(S2.loc["BASE|full", k]) for k in ("D", "D_lo", "D_hi")}
        dec["c4_confirm_A_lm_hits"] = [n for n, row in S2.iterrows() if row.family == "S4" and row["rank"] <= 128
                                       and row.method not in ("bn_rand", "shuffle", "noanchor", "static") and grade(row, .02, .9) != "no"]
        dec["c4_confirm_B_lm_hits"] = [n for n, row in S2.iterrows() if row.family == "S4" and row["rank"] <= 256
                                       and row.method not in ("bn_rand", "shuffle", "noanchor", "static") and grade(row, .05, .8) != "no"]
    if items:
        dec["mc_macro"] = {p: macro_drop(items, p) for p in items[next(iter(items))].policy.unique()}
    write_json(OUT / "decisions.json", dec)
    print(json.dumps({k: (v["status"] if isinstance(v, dict) and "status" in v else v) for k, v in dec.items()
                      if k not in ("mc_macro",)}, indent=1, default=str))


if __name__ == "__main__":
    main()
