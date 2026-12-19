"""Pilot v2 development analysis (CPU): Stages 7, 8, 9 on dev2 (exploratory; selection inputs for the freeze).

  scripts/slurm/submit_v2.sh --cpu --name an-dev --time 00:20:00 -- scripts/v2_analyze_dev.py --stages 7,8

Writes results/pilot_v2/explore/analysis/stage{7,8,9}.json (+ CSV tables). Decision E (geometric explanation) is
computed here exactly as pre-registered (PILOT_V2_PLAN.md §11): 2-D grid surface (α, β) → bilinear prediction of the
Haar G2 rank curve at the measured (mean a, RMS ε/‖δ‖); held-out explained fraction 1 − SSE/SST over the 12
non-trivial ranks (seed means); G2 is never used to build the predictor.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank import stats as ST  # noqa: E402
from looprank.common import RES2, write_json  # noqa: E402
from looprank.v2an import Sweep, load_sweep  # noqa: E402

EXP = RES2 / "explore"
OUT = EXP / "analysis"
RANKS = [0, 32, 64, 128, 256, 512, 768, 1024, 1280, 1536, 1792, 1920, 2016, 2048]
NONTRIV = [r for r in RANKS if 0 < r < 2048]
ALPHAS = [0, 0.25, 0.5, 0.75, 1.0]
BETAS = [0, 0.1, 0.25, 0.5, 0.75, 1.0]
CONDS = ["G2", "G3", "G4", "G5", "G5r", "G6", "G7", "G8", "G9"]


def sweep_of(*tags, set_="dev2", root=None):
    fr, dg = [], []
    for t in tags:
        p = (root / f"s9_{set_}_{t}") if root else EXP / f"sweep_{set_}_{t}"
        if (p / "per_doc.parquet").exists():
            a, b = load_sweep(p)
            fr.append(a)
            if b is not None:
                dg.append(b)
    return Sweep(fr, dg) if fr else None


def stage7(S):
    rows = {}
    for c in ("BASE|full1", "BASE|full2", "BASE|full3", "BASE|full4", "BASE|static", "UPD|zero|b1|r0", "UPD|zero|b2|r0",
              "UPD|zero|b12|r0", "UPD|zero|b123|r0"):
        d = S.diff(c, "BASE|full4")
        rows[c] = {"nll": S.mean(c), "ppl": float(np.exp(S.mean(c))), "kl": S.mean(c, "kl"), "top1": S.mean(c, "top1"),
                   "dnll": d["diff"], "dnll_lo": d["lo"], "dnll_hi": d["hi"]}
    nll = {t: S.sums(f"BASE|full{t}") for t in (1, 2, 3, 4)}
    gains = {}
    for t in (2, 3, 4):
        g = ST.paired_diff(S.ntok, nll[t - 1], nll[t], S.W)
        gains[f"g{t}"] = g
    second = {"g2_minus_g3": ST.paired_diff(S.ntok, nll[1] - nll[2], nll[2] - nll[3], S.W),
              "g3_minus_g4": ST.paired_diff(S.ntok, nll[2] - nll[3], nll[3] - nll[4], S.W)}
    zero = S.interaction("UPD|zero|b12|r0", "UPD|zero|b1|r0", "UPD|zero|b2|r0")
    ident = json.loads((EXP / "sweep_dev2_s78" / "identities.json").read_text())
    return {"table": rows, "marginal_gains": gains, "second_differences": second, "zero_interaction": zero,
            "identities": ident,
            "note": "zero(b1), zero(b2) == 3 loops and zero(b1+b2) == 2 loops bit-identically (identities.json); "
                    "the zero super-additivity ratio is (Δ2)/(Δ3+Δ3) = ratio"}


def stage8(S):
    out = {"table": [], "worst": {}, "E": {}, "twins": {}, "energy_direction": {}}
    full = "BASE|full4"
    base_d = {c: S.diff(c, full) for c in ("GEO|G0|b1", "GEO|G1|b1")}
    out["G0"], out["G1"] = base_d["GEO|G0|b1"], base_d["GEO|G1|b1"]
    for r in RANKS:
        seeds = (0, 1, 2) if 0 < r < 2048 else (0,)
        conds = CONDS if 0 < r < 2048 else ["G2", "G3", "G4"]
        for c in conds:
            cf = [f"GEO|{c}|b1|r{r}|s{s}" for s in seeds]
            if not S.has(cf[0]):
                continue
            d = S.diff(cf, full)
            per_seed = [S.diff(x, full)["diff"] for x in cf if S.has(x)]
            row = {"rank": r, "cond": c, "dnll": d["diff"], "lo": d["lo"], "hi": d["hi"], "kl": S.mean(cf, "kl"),
                   "seed_sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None, "per_seed": per_seed}
            for key in ("a", "eps_rel2", "par", "orth_rel2", "rad_rel", "norm_new", "norm_nat", "err_norm"):
                vals = [S.dmean(x, f"{key}_b1") for x in cf]
                vals = [v for v in vals if v is not None]
                row[key] = float(np.mean(vals)) if vals else None
            out["table"].append(row)
    tab = pd.DataFrame(out["table"])
    g2 = tab[(tab.cond == "G2") & tab["rank"].isin(NONTRIV)].set_index("rank")
    # worst rank + bootstrap frequency of the argmax (seed-mean curves, resampled documents)
    out["worst"]["point_rank"] = int(g2.dnll.idxmax())
    curves = np.stack([(S.W @ (S.sums([f"GEO|G2|b1|r{r}|s{s}" for s in (0, 1, 2)]) - S.sums(full))) / (S.W @ S.ntok)
                       for r in NONTRIV], 1)
    am = np.array(NONTRIV)[curves.argmax(1)]
    out["worst"]["bootstrap_argmax_freq"] = {int(k): float(v) for k, v in zip(*np.unique(am, return_counts=True))}
    out["worst"]["bootstrap_argmax_freq"] = {k: v / len(am) for k, v in out["worst"]["bootstrap_argmax_freq"].items()}
    out["worst"]["d_over_2"] = 1024
    # ---------------- decision E: grid surface -> held-out prediction of the G2 curve
    def grid_surface(sums_fn):
        Z = np.zeros((len(ALPHAS), len(BETAS)))
        for i, al in enumerate(ALPHAS):
            for j, be in enumerate(BETAS):
                Z[i, j] = sums_fn([f"GEO|grid|b1|a{al}_b{be}|e{e}" for e in (0, 1)])
        return RegularGridInterpolator((ALPHAS, BETAS), Z, method="linear")

    coords = np.array([[g2.loc[r, "a"], np.sqrt(g2.loc[r, "eps_rel2"])] for r in NONTRIV])
    pt_fn = lambda cf: S.diff(cf, full)["diff"]  # noqa: E731
    surf = grid_surface(pt_fn)
    pred = surf(coords)
    y = g2.loc[NONTRIV, "dnll"].values
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    # bootstrap of the explained fraction (documents resampled; surface and target recomputed in each replicate)
    full_s = S.sums(full)
    gridv = {(al, be): S.sums([f"GEO|grid|b1|a{al}_b{be}|e{e}" for e in (0, 1)]) - full_s for al in ALPHAS for be in BETAS}
    g2v = [S.sums([f"GEO|G2|b1|r{r}|s{s}" for s in (0, 1, 2)]) - full_s for r in NONTRIV]
    den = S.W @ S.ntok
    r2b = []
    for b in range(S.W.shape[0]):
        w = S.W[b]
        Z = np.array([[w @ gridv[(al, be)] / den[b] for be in BETAS] for al in ALPHAS])
        p = RegularGridInterpolator((ALPHAS, BETAS), Z)(coords)
        yy = np.array([w @ v / den[b] for v in g2v])
        r2b.append(1 - ((yy - p) ** 2).sum() / ((yy - yy.mean()) ** 2).sum())
    lo, hi = ST.ci(r2b)
    grade = "holds" if r2 >= 0.8 else ("partial" if r2 >= 0.5 else "does not hold")
    out["E"] = {"explained_fraction_heldout": float(r2), "lo": lo, "hi": hi, "grade": grade, "pred": pred.tolist(),
                "target": y.tolist(), "ranks": NONTRIV, "coords_a_beta": coords.tolist(),
                "grid_dnll": {f"a{al}_b{be}": pt_fn([f"GEO|grid|b1|a{al}_b{be}|e{e}" for e in (0, 1)])
                              for al in ALPHAS for be in BETAS},
                "grid_kl": {f"a{al}_b{be}": S.mean([f"GEO|grid|b1|a{al}_b{be}|e{e}" for e in (0, 1)], "kl")
                            for al in ALPHAS for be in BETAS},
                "grid_norm_new": {f"a{al}_b{be}": float(np.mean([S.dmean(f"GEO|grid|b1|a{al}_b{be}|e{e}", "norm_new_b1")
                                                                 for e in (0, 1)])) for al in ALPHAS for be in BETAS}}
    # counterfactual twin G5 vs G2 (and G5r, G7, G9, G3, G4) per rank, paired, seed-averaged
    cmp = {}
    for r in NONTRIV:
        g2c = [f"GEO|G2|b1|r{r}|s{s}" for s in (0, 1, 2)]
        cmp[r] = {c: S.diff([f"GEO|{c}|b1|r{r}|s{s}" for s in (0, 1, 2)], g2c) for c in ("G5", "G5r", "G7", "G9", "G3", "G4", "G8")}
    out["E"]["twin_minus_G2"] = cmp
    # ---------------- twins of structured projections (Δ-PCA d1, v1 learned) at b1
    for nm, r in [(f"dpca{r}", r) for r in (32, 128, 512, 1024)] + [("v1_r128_cpca_big", 128)]:
        g = f"GEO|G2|b1|r{r}|{nm}"
        if not S.has(g):
            continue
        rec = {"G2": S.diff(g, full), "a": S.dmean(g, "a_b1"), "eps_rel2": S.dmean(g, "eps_rel2_b1")}
        for c in ("G3", "G4", "G5", "G5r", "G7", "G9"):
            rec[c] = S.diff(f"GEO|{c}|b1|r{r}|{nm}", full)
            rec[f"{c}_minus_G2"] = S.diff(f"GEO|{c}|b1|r{r}|{nm}", g)
        # Haar projection at the same rank for comparison
        rec["haar_G2"] = S.diff([f"GEO|G2|b1|r{r}|s{s}" for s in (0, 1, 2)], full)
        rec["structured_minus_haar_G2"] = S.diff(g, [f"GEO|G2|b1|r{r}|s{s}" for s in (0, 1, 2)])
        # what a random direction would cost at this projection's own (a, ‖ε‖) per the held-out grid surface
        if rec["a"] is not None:
            from scipy.interpolate import RegularGridInterpolator as RGI
            Z = np.array([[out["E"]["grid_dnll"][f"a{al}_b{be}"] for be in BETAS] for al in ALPHAS])
            rec["grid_pred_at_own_coords"] = float(RGI((ALPHAS, BETAS), Z)([[rec["a"], np.sqrt(rec["eps_rel2"])]])[0])
        out["twins"][nm] = rec
    # b2 and b1+b2 rank curves (P1): seed-averaged ΔNLL per condition
    for pos in ("b2", "b12"):
        rows = []
        for r in (32, 128, 512, 1024, 1536, 2016):
            for c in ("G2", "G3", "G4", "G5", "G7"):
                cf = [f"GEO|{c}|{pos}|r{r}|s{s}" for s in (0, 1, 2)]
                if S.has(cf[0]):
                    d = S.diff(cf, full)
                    rows.append({"rank": r, "cond": c, "dnll": d["diff"], "lo": d["lo"], "hi": d["hi"]})
        out[f"table_{pos}"] = rows
    return out


def stage9(S):
    """Interaction terms and matched controls (dev2)."""
    out = {"zero": S.interaction("ACC|zero|b12", "ACC|zero|b1", "ACC|zero|b2"), "methods": {}}
    meths = sorted({c.split("|")[1] for c in S.piv["nll"].columns if c.startswith("ACC|") and "(" not in c
                    and not c.split("|")[1].startswith("beta") and c.split("|")[1] != "zero"})
    for m in meths:
        tri = (f"ACC|{m}|b12", f"ACC|{m}|b1", f"ACC|{m}|b2")
        rec = {"I": S.interaction(*tri)}
        if rec["I"] is None:
            continue
        rec["I_minus_I_zero"] = S.interaction_diff(tri, ("ACC|zero|b12", "ACC|zero|b1", "ACC|zero|b2"))
        for ctl in ("GM", "NM", "LM", "KM"):
            ct = (f"ACC|{ctl}({m})|b12", f"ACC|{ctl}({m})|b1", f"ACC|{ctl}({m})|b2")
            if all(S.has(x) for x in ct):
                rec[f"I_{ctl}"] = S.interaction(*ct)
                rec[f"I_minus_I_{ctl}"] = S.interaction_diff(tri, ct)
                rec[f"{ctl}_single_match"] = {"b1": S.diff(ct[1], tri[1]), "b2": S.diff(ct[2], tri[2]),
                                              "kl_b1": [S.mean(ct[1], "kl"), S.mean(tri[1], "kl")],
                                              "kl_b2": [S.mean(ct[2], "kl"), S.mean(tri[2], "kl")]}
        # pre-registered D test per control: I_m − I_ctrl > 0 (CI) and >= 0.2·I_m
        for ctl in ("GM", "LM"):
            k = f"I_minus_I_{ctl}"
            if k in rec:
                d = rec[k]
                rec[f"specific_vs_{ctl}"] = bool(d["lo"] > 0 and d["diff"] >= 0.2 * rec["I"]["I"])
        # secondary (A5): v1's update-projection definition of the single-b2 condition; L11 is the same closed loop
        if S.has(f"ACC|{m}|b2upd"):
            tu = (f"ACC|{m}|b12", f"ACC|{m}|b1", f"ACC|{m}|b2upd")
            u = {"I": S.interaction(*tu), "b12upd_minus_b12": S.diff(f"ACC|{m}|b12upd", f"ACC|{m}|b12"),
                 "I_minus_I_zero": S.interaction_diff(tu, ("ACC|zero|b12", "ACC|zero|b1", "ACC|zero|b2"))}
            for ctl in ("GM", "NM", "LM", "KM"):
                ct = (f"ACC|{ctl}({m})|b12", f"ACC|{ctl}({m})|b1", f"ACC|{ctl}({m})|b2upd")
                if ctl in ("LM", "KM"):
                    ct = (f"ACC|{ctl}({m})|b12upd", f"ACC|{ctl}({m})|b1", f"ACC|{ctl}({m})|b2upd")
                if all(S.has(x) for x in ct):
                    u[f"I_{ctl}"] = S.interaction(*ct)
                    u[f"I_minus_I_{ctl}"] = S.interaction_diff(tu, ct)
            for ctl in ("GM", "LM"):
                k = f"I_minus_I_{ctl}"
                if k in u:
                    u[f"specific_vs_{ctl}"] = bool(u[k]["lo"] > 0 and u[k]["diff"] >= 0.2 * u["I"]["I"])
            rec["upd"] = u
        out["methods"][m] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="7,8")
    ap.add_argument("--confirm-set", default="", help="Stage 9 (and 7) recheck on a confirmation set (results/pilot_v2/confirm)")
    a = ap.parse_args()
    if a.confirm_set:
        root = RES2 / "confirm"
        S9 = sweep_of("s9", set_=a.confirm_set, root=root)
        res = {"set": a.confirm_set, "stage9": stage9(S9)}
        S7 = sweep_of("s9", set_=a.confirm_set, root=root)
        if S7.has("BASE|full1"):
            res["stage7_zero_interaction"] = S7.interaction("UPD|zero|b12|r0", "UPD|zero|b1|r0", "UPD|zero|b2|r0")
            res["full3_dnll"] = S7.diff("BASE|full3", "BASE|full4")
        write_json(root / "analysis_s9.json", res)
        print("done")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    st = a.stages.split(",")
    if "7" in st or "8" in st:
        S = sweep_of("s78")
        if "7" in st:
            write_json(OUT / "stage7.json", stage7(S))
        if "8" in st:
            S8 = sweep_of("s78", "s8x")
            r8 = stage8(S8)
            write_json(OUT / "stage8.json", r8)
            pd.DataFrame(r8["table"]).drop(columns=["per_seed"]).to_csv(OUT / "stage8_b1_table.csv", index=False)
    if "9" in st:
        S9 = sweep_of("s9", "s9upd", "s9cal", "s9if", "s9ifcal")
        write_json(OUT / "stage9.json", stage9(S9))
    print("done")


if __name__ == "__main__":
    main()
