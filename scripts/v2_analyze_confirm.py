"""Pilot v2 confirmation analysis (CPU): decisions A, B, C, F on confirm2 (+ cross2, historical sets, mc2_*), D recheck on
confirm2, E from dev2. Reads the frozen config for arms / seeds; never re-selects anything.

  scripts/slurm/submit_v2.sh --cpu --name an-confirm --time 00:30:00 -- scripts/v2_analyze_confirm.py

Writes results/pilot_v2/confirm/analysis/{lm_<set>.csv, arms_<set>.csv, mc.csv, decisions.json}.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank import stats as ST  # noqa: E402
from looprank.common import DATA, RES2, ROOT, write_json  # noqa: E402
from looprank.data import SeqSet  # noqa: E402
from looprank.freeze import verify_frozen  # noqa: E402
from looprank.v2an import Sweep, load_sweep  # noqa: E402

CONF = RES2 / "confirm"
OUT = CONF / "analysis"
FULL, STATIC, FULL3 = "BASE|full4", "BASE|static", "BASE|full3"
NGRAM = 13


# ------------------------------------------------------------------------------------------------ near-duplicates (A6)
def ngram_hashes(ss):
    out = []
    mult = np.uint64(1000003)
    for i in range(len(ss.lengths)):
        t = ss.ids[i, 1:ss.lengths[i]].astype(np.uint64)
        if len(t) < NGRAM:
            out.append(np.zeros(0, np.uint64))
            continue
        h = np.zeros(len(t) - NGRAM + 1, np.uint64)
        with np.errstate(over="ignore"):
            for j in range(NGRAM):
                h = h * mult + t[j:len(t) - NGRAM + 1 + j] + np.uint64(1)
        out.append(h)
    return out


def near_dup_docs(eval_name="confirm2", ref_name="train2", thr=0.5):
    ev_ss, ref_ss = SeqSet.load(DATA / f"{eval_name}.npz"), SeqSet.load(DATA / f"{ref_name}.npz")
    ev = ngram_hashes(ev_ss)
    ref = np.unique(np.concatenate(ngram_hashes(ref_ss)))
    bad = set()
    for i, h in enumerate(ev):
        if len(h):
            pos = np.searchsorted(ref, h).clip(max=len(ref) - 1)
            if (ref[pos] == h).mean() >= thr:
                bad.add(str(ev_ss.doc[i]))
    return sorted(bad)


# ------------------------------------------------------------------------------------------------ LM
def lm_row(S, cfgs):
    res = S.lm(cfgs)
    v3 = S.diff(cfgs, FULL3)
    out = {k: res[k] for k in ("dnll", "dnll_lo", "dnll_hi", "rel_ppl", "rel_ppl_lo", "rel_ppl_hi", "R", "R_lo", "R_hi",
                               "kl", "D", "D_lo", "D_hi", "D_valid")}
    return out | {"dnll_vs3": v3["diff"], "dnll_vs3_lo": v3["lo"], "dnll_vs3_hi": v3["hi"]}


def reduction(S, base, new):
    sb, sn, sf = S.sums(base), S.sums(new), S.sums(FULL)
    r = ST.ratio_of_diffs(S.ntok, sb, sn, sb, sf, S.W)
    d = ST.paired_diff(S.ntok, sb, sn, S.W)
    return {"rel_reduction": r["ratio"], "lo": r["lo"], "hi": r["hi"], "abs_diff": d["diff"], "abs_lo": d["lo"], "abs_hi": d["hi"]}


def arm_runs(cfg, arm):
    return {v["seed"]: f"IF|{k}" for k, v in cfg["ifaces"].items() if v["arm"] == arm}


def compare(S, cfg, base_arm, new_arm):
    b, n = arm_runs(cfg, base_arm), arm_runs(cfg, new_arm)
    seeds = sorted(set(b) & set(n))
    rec = {"base": base_arm, "new": new_arm, "seeds": seeds,
           **reduction(S, [b[s] for s in seeds], [n[s] for s in seeds]),
           "per_seed_gain": {s: S.diff(b[s], n[s])["diff"] for s in seeds}}
    rec["all_seeds_same_sign"] = bool(len(seeds) and all(v > 0 for v in rec["per_seed_gain"].values()))
    return rec


def grade_reduction(rec, thr=0.20):
    if rec["lo"] > 0 and rec["rel_reduction"] >= thr and rec["all_seeds_same_sign"]:
        g = "holds"
    elif rec["abs_lo"] > 0 and 0 < rec["rel_reduction"]:
        g = "partial" if rec["rel_reduction"] < thr else "holds (CI/seed condition not met → partial)"
    else:
        g = "does not hold"
    if len(rec["seeds"]) < 3:
        g += " [downgraded: <3 seeds]"
    return g


def go_grade(row, rel_max, r_min):
    lnmax = math.log(1 + rel_max)
    if not row["D_valid"]:
        return "INCONCLUSIVE"
    if row["dnll_hi"] <= lnmax and row["R_lo"] >= r_min:
        return "confirmed"
    if row["dnll"] <= lnmax and row["R"] >= r_min:
        return "point"
    return "no"


# ------------------------------------------------------------------------------------------------ MC
def mc_tables(cfg):
    recs, items = [], {}
    for task in cfg["mc_tasks"]:
        p = CONF / f"mc_{task}" / "per_item.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        items[task] = df
        piv = {m: df.pivot(index="pos", columns="policy", values=m) for m in ("acc", "acc_norm")}
        W = ST.boot_weights(len(piv["acc"]))
        for m in ("acc_norm", "acc"):
            full, static, f3 = (piv[m][c].values for c in (FULL, "BASE|full2", FULL3))
            fs = ST.acc_paired(full, static, W=W)
            for pol in piv[m].columns:
                c = piv[m][pol].values
                d = ST.acc_paired(full, c, W=W)
                d3 = ST.acc_paired(f3, c, W=W)
                with np.errstate(divide="ignore", invalid="ignore"):
                    rr = ((W @ (c - static)) / len(c)) / ((W @ (full - static)) / len(c))
                recs.append({"task": task, "metric": m, "policy": pol, "n": len(c), "acc": 100 * c.mean(),
                             "drop_pp": d["diff_pp"], "drop_lo": d["lo"], "drop_hi": d["hi"],
                             "drop_vs3_pp": d3["diff_pp"], "drop_vs3_lo": d3["lo"], "drop_vs3_hi": d3["hi"],
                             "full_minus_static_pp": fs["diff_pp"], "fs_lo": fs["lo"], "fs_hi": fs["hi"],
                             "R_mc": (c.mean() - static.mean()) / (full.mean() - static.mean()) if full.mean() != static.mean() else np.nan,
                             "R_mc_lo": ST.ci(rr)[0], "R_mc_hi": ST.ci(rr)[1]})
    return pd.DataFrame(recs), items


def macro_drop(items, pols, metric="acc_norm"):
    """Macro-average over tasks of the drop full − mean_over(pols) (pp); pols = seeds of one arm (averaged per item)."""
    pts, bss = [], []
    for task, df in items.items():
        piv = df.pivot(index="pos", columns="policy", values=metric)
        if not all(p in piv.columns for p in pols):
            return None
        W = ST.boot_weights(len(piv))
        diff = piv[FULL].values - piv[pols].mean(axis=1).values
        pts.append(100 * diff.mean())
        bss.append(100 * (W @ diff) / len(diff))
    if not pts:
        return None
    bs = np.mean(np.stack(bss), 0)
    lo, hi = ST.ci(bs)
    return {"drop_pp": float(np.mean(pts)), "lo": lo, "hi": hi, "tasks": list(items)}


def main():
    fz = verify_frozen(ROOT / "configs" / "pilot_v2_confirm.json", require_clean=False)
    cfg = fz["config"]
    OUT.mkdir(parents=True, exist_ok=True)
    arms = sorted({v["arm"] for v in cfg["ifaces"].values()})
    dec = {"frozen_config_sha256": fz["file_sha256"], "selection": cfg["selection"]}
    sweeps = {}
    for name in cfg["lm_sets"]:
        d = CONF / f"lm_{name}"
        if not (d / "per_doc.parquet").exists():
            continue
        df, dg = load_sweep(d)
        S = Sweep([df], [dg])
        sweeps[name] = S
        rows = [{"policy": c, **lm_row(S, c)} for c in S.piv["nll"].columns if c != FULL]
        pd.DataFrame(rows).to_csv(OUT / f"lm_{name}.csv", index=False)
        ar = []
        for arm in arms:
            runs = arm_runs(cfg, arm)
            per = [S.diff(c, FULL)["diff"] for c in runs.values()]
            ar.append({"arm": arm, "n_seeds": len(runs), "seed_sd_dnll": float(np.std(per, ddof=1)) if len(per) > 1 else None,
                       **lm_row(S, list(runs.values()))})
        pd.DataFrame(ar).to_csv(OUT / f"arms_{name}.csv", index=False)
    S = sweeps.get("confirm2")
    if S is not None:
        sel = cfg["selection"]
        t0 = [a for a in arms if a.startswith("M1-r128-T0")][0]
        dec["A"] = {}
        for k in ("T_star_r128_any", "T_star_r128_prereg"):
            rec = compare(S, cfg, t0, sel[k])
            rec["grade"] = grade_reduction(rec)
            dec["A"][k] = rec
        dec["B"], dec["C"] = {}, {}
        for r in (64, 128, 32):
            m1, m3 = f"M1-r{r}-T2", f"M3-r{r}-T2"
            if m1 not in arms or m3 not in arms:
                continue
            rec = compare(S, cfg, m1, m3)
            rec["grade"] = grade_reduction(rec)
            dec["B"][f"r{r}"] = rec
            g3 = rec["abs_diff"]
            m2 = sel.get(f"M2_best_r{r}")
            c = {"G_M3": g3, "G_M3_ci": [rec["abs_lo"], rec["abs_hi"]]}
            if m2 in arms:
                c2 = compare(S, cfg, m1, m2)
                c["M2_arm"], c["G_M2"], c["G_M2_ci"] = m2, c2["abs_diff"], [c2["abs_lo"], c2["abs_hi"]]
                c3 = compare(S, cfg, m2, m3)
                c["M3_minus_M2"] = {"diff": c3["abs_diff"], "lo": c3["abs_lo"], "hi": c3["abs_hi"]}
                if g3 > 0:
                    c["C_holds"] = bool(c["G_M2"] >= 0.5 * g3)
                    c["independent_directions_necessary"] = bool(rec["abs_lo"] > 0 and c["G_M2"] < 0.5 * g3 and c3["abs_lo"] > 0)
                else:
                    c["C_holds"] = None
                    c["note"] = "G_M3 <= 0: no M3 gain to explain"
            m3a = f"M3a-r{r}-T2"
            if m3a in arms:
                c["M3a"] = compare(S, cfg, m1, m3a)
            dec["C"][f"r{r}"] = c
        # main pair at the T* budget (plan §8: M1 vs the dev2-best untied interface re-trained at T*)
        tstar = sel["T_star_r128_any"]
        bud = tstar.split("-")[2]
        m3t = f"M3-r128-{bud}"
        if bud != "T2" and m3t in arms:
            rec = compare(S, cfg, tstar, m3t)
            rec["grade"] = grade_reduction(rec)
            dec["B"]["r128_Tstar"] = rec
        if "M1-r128-T2" in arms and "M3-r64-T2" in arms:
            dec["B"]["param_matched_M1r128_vs_M3r64"] = compare(S, cfg, "M1-r128-T2", "M3-r64-T2")
        # near-duplicate sensitivity (A6)
        bad = near_dup_docs()
        keep = [i for i, d in enumerate(S.docs) if str(d) not in bad]
        dec["A6_near_dup_docs"] = bad
        sens = {}
        for arm in arms:
            runs = list(arm_runs(cfg, arm).values())
            nt = S.ntok[keep]
            f, s_, c = (S.sums(x)[keep] for x in (FULL, STATIC, runs))
            res = ST.lm_compare(nt, f, s_, c, ST.boot_weights(len(keep)))
            sens[arm] = {"dnll": res["dnll"], "R": res["R"], "R_lo": res["R_lo"], "R_hi": res["R_hi"]}
        dec["A6_sensitivity_confirm2"] = sens
    # MC
    mc, items = mc_tables(cfg)
    if len(mc):
        mc.to_csv(OUT / "mc.csv", index=False)
        dec["mc_macro_drop"] = {}
        for p in [FULL3, "BASE|full2", "PCA|r128", "V1|r128"]:
            dec["mc_macro_drop"][p] = macro_drop(items, [p])
        for arm in cfg["mc_arms"]:
            dec["mc_macro_drop"][arm] = macro_drop(items, list(arm_runs(cfg, arm).values()))
    # F: Go grading per arm (confirm2), with cross2 replication and ΔNLL_vs3
    if S is not None:
        F = {}
        A2 = pd.read_csv(OUT / "arms_confirm2.csv").set_index("arm")
        X2 = pd.read_csv(OUT / "arms_cross2.csv").set_index("arm") if (OUT / "arms_cross2.csv").exists() else None
        for arm, row in A2.iterrows():
            r = int(arm.split("-r")[1].split("-")[0])
            mcd = dec.get("mc_macro_drop", {}).get(arm)
            sg = go_grade(row, 0.02, 0.90) if r <= 128 else "n/a"
            g = go_grade(row, 0.05, 0.80) if r <= 256 else "n/a"
            rec = {"r": r, "n_seeds": int(row.n_seeds), "dnll": row.dnll, "rel_ppl": row.rel_ppl, "R": row.R, "R_lo": row.R_lo,
                   "dnll_vs3": row.dnll_vs3, "dnll_vs3_lo": row.dnll_vs3_lo, "strong_go_lm": sg, "go_lm": g,
                   "mc_macro_drop": mcd}
            if X2 is not None and arm in X2.index:
                rec["cross2"] = {"dnll": X2.loc[arm, "dnll"], "rel_ppl": X2.loc[arm, "rel_ppl"], "R": X2.loc[arm, "R"],
                                 "strong_go_lm": go_grade(X2.loc[arm], 0.02, 0.90), "go_lm": go_grade(X2.loc[arm], 0.05, 0.80)}
            rec["worse_than_full3"] = bool(row.dnll_vs3_lo > 0)
            F[arm] = rec
        dec["F"] = F
    # P1: Ouro-2.6B replication of M1 vs M3 (r128, T2, 1 seed; downgraded)
    if cfg.get("ouro26"):
        o = {}
        oc = cfg["ouro26"]
        for name in oc["lm_sets"]:
            d = CONF / f"ouro26_lm_{name}"
            if not (d / "per_doc.parquet").exists():
                continue
            df, dg = load_sweep(d)
            So = Sweep([df], [dg])
            rows = [{"policy": c, **lm_row(So, c)} for c in So.piv["nll"].columns if c != FULL]
            pd.DataFrame(rows).to_csv(OUT / f"ouro26_lm_{name}.csv", index=False)
            m1 = [k for k in oc["ifaces"] if "-M1-" in k]
            m3 = [k for k in oc["ifaces"] if "-M3-" in k]
            rec = {"rows": {r["policy"]: {k: r[k] for k in ("dnll", "rel_ppl", "R", "R_lo", "R_hi", "dnll_vs3")} for r in rows}}
            if m1 and m3:
                rr = reduction(So, [f"IF|{m1[0]}"], [f"IF|{m3[0]}"])
                rec["M3_vs_M1"] = {**rr, "grade": "single seed, single model: descriptive only"}
            o[name] = rec
        dec["ouro26"] = o
    # D recheck on confirm2 and E (dev2) are copied from their analyses
    d9 = CONF / "analysis_s9.json"
    if d9.exists():
        dec["D_confirm2"] = json.loads(d9.read_text())
    s8 = RES2 / "explore" / "analysis" / "stage8.json"
    if s8.exists():
        e = json.loads(s8.read_text())["E"]
        dec["E_dev2"] = {k: e[k] for k in ("explained_fraction_heldout", "lo", "hi", "grade")}
    write_json(OUT / "decisions.json", dec)
    print(json.dumps({k: v for k, v in dec.items() if k not in ("F", "A6_sensitivity_confirm2")}, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
