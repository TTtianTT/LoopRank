"""Pilot v2 Stage 10/11 development analysis (CPU): training records + dev2 evaluation of every checkpoint.

  scripts/slurm/submit_v2.sh --cpu --name an-train --time 00:20:00 -- scripts/v2_analyze_train.py

Inputs: results/pilot_v2/explore/train/<run>.json (training records) and the dev2 interface sweeps
results/pilot_v2/explore/sweep_dev2_if*/ (policies IF|<run>|b12|kl / nll), merged with sweep_dev2_s78 (static, full3).
Outputs: results/pilot_v2/explore/analysis/{runs.csv, arms.csv, stage10.json, stage11.json}.
All numbers are dev2 (exploratory); decisions are made on confirm2 (v2_analyze_confirm.py).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank import stats as ST  # noqa: E402
from looprank.common import RES2, write_json  # noqa: E402
from looprank.v2an import Sweep, load_sweep  # noqa: E402

EXP = RES2 / "explore"
OUT = EXP / "analysis"
RUN_RE = re.compile(r"^(?P<fam>M[0-9a-z]+)-r(?P<r>\d+)-(?P<bud>T\d)-s(?P<seed>\d+)(?:-(?P<tag>[\w.\-]+))?$")
FULL, STATIC, FULL3 = "BASE|full4", "BASE|static", "BASE|full3"


def runs_table():
    rows = []
    jobs = {p.stem[4:]: json.loads(p.read_text()) for p in (EXP / "train").glob("job_*.json")}
    for p in sorted((EXP / "train").glob("*.json")):
        m = RUN_RE.match(p.stem)
        if p.name.startswith(("probe", "job_")) or not m:
            continue
        d = json.loads(p.read_text())
        cur = {c["step"]: c for c in d["curve"]}
        b = cur.get(d["best_kl_step"], {})
        last = d["curve"][-1]
        job = jobs.get(d["job"], {})
        gpuh = job.get("elapsed_s", np.nan) / 3600 * d.get("compute_share", np.nan)
        st = (b.get("stats") or {}).get("1", {})
        rows.append({
            "run": p.stem, "family": m["fam"], "r": int(m["r"]), "budget": m["bud"], "seed": int(m["seed"]),
            # T0/T1 exist only at the v1 LR (their first runs predate the -v1lr suffix, plan §13 A2)
            "tag": (m["tag"] or "") if m["bud"] not in ("T0", "T1") else "v1lr", "lr_frame": d["lr_frame"], "lr_core": d.get("lr_core"), "init": d["meta"]["init"],
            "max_steps": d["max_steps"], "prior_steps": d.get("prior_steps", 0), "steps_run": d["steps_run"],
            "stop_reason": d["stop_reason"], "best_kl_step": d["best_kl_step"], "es2_best_kl": d["best_kl"],
            "best_nll_step": d["best_nll_step"], "es2_best_nll": d["best_nll"],
            "saturation_unproven": d["saturation_unproven"],
            "train_kl_at_best": b.get("train_kl"), "gap_at_best": b.get("gap"),
            "train_kl_last": last.get("train_kl"), "es2_kl_last": last.get("es_kl"),
            "grad_norm_mean_last": last.get("grad_norm_mean"), "grad_norm_max_last": last.get("grad_norm_max"),
            "tokens_seen": d["tokens_seen"], "unique_seqs": d["unique_seqs_stream_end"],
            "n_trainable": d["n_trainable"], "dof": d["theoretical_dof"], "gpu_h_share": gpuh, "job": d["job"],
            "sv_max": st.get("sv_max"), "sv_min": st.get("sv_min"), "eff_rank": st.get("eff_rank_entropy"),
            "enc_dec_cos_mean": st.get("enc_dec_cos_mean"), "rel_nonsymmetry": st.get("rel_nonsymmetry"),
            "orth_err": max(st.get("orth_err_w", 0) or 0, st.get("orth_err_v", 0) or 0),
        })
    return pd.DataFrame(rows)


def dev_sweep():
    fr, dg = [], []
    for p in sorted(EXP.glob("sweep_dev2_*")):
        if p.name.split("sweep_dev2_")[1].startswith(("if", "s78")) and (p / "per_doc.parquet").exists():
            a, b = load_sweep(p)
            if not p.name.endswith("s78"):
                a = a[a.cfg.str.startswith(("IF|", "BN|", "BASE|full4"))]
            else:
                a = a[a.cfg.isin([FULL, STATIC, FULL3, "BASE|full2"])]
            fr.append(a)
            if b is not None:
                dg.append(b)
    return Sweep(fr, dg)


def arm_key(r):
    return f"{r.family}-r{r.r}-{r.budget}{('-' + r.tag) if r.tag else ''}"


def lm_row(S, cfgs):
    res = S.lm(cfgs)
    v3 = S.diff(cfgs, FULL3)
    return {k: res[k] for k in ("dnll", "dnll_lo", "dnll_hi", "rel_ppl", "rel_ppl_lo", "rel_ppl_hi", "R", "R_lo", "R_hi",
                                "kl", "kl_lo", "kl_hi")} | {"dnll_vs3": v3["diff"], "dnll_vs3_lo": v3["lo"], "dnll_vs3_hi": v3["hi"]}


def reduction(S, base, new):
    """Relative reduction of the residual ΔNLL: (Δ_base − Δ_new)/Δ_base, CI by document bootstrap (seed-averaged)."""
    sb, sn, sf = S.sums(base), S.sums(new), S.sums(FULL)
    r = ST.ratio_of_diffs(S.ntok, sb, sn, sb, sf, S.W)
    d = ST.paired_diff(S.ntok, sb, sn, S.W)
    return {"rel_reduction": r["ratio"], "lo": r["lo"], "hi": r["hi"], "abs_diff": d["diff"], "abs_lo": d["lo"], "abs_hi": d["hi"]}


def per_seed_signs(S, base_runs, new_runs):
    """Seed-paired differences Δ_base(s) − Δ_new(s) for seeds present in both (positive = new is better)."""
    out = {}
    for s, b in base_runs.items():
        if s in new_runs and S.has(b) and S.has(new_runs[s]):
            out[s] = S.diff(b, new_runs[s])["diff"]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R = runs_table()
    S = dev_sweep()
    R["cfg"] = [f"IF|{n}|b12|kl" for n in R.run]
    R["has_dev2"] = [S.has(c) for c in R.cfg]
    for i, rw in R[R.has_dev2].iterrows():
        m = lm_row(S, rw.cfg)
        for k in ("dnll", "rel_ppl", "R", "kl", "dnll_vs3"):
            R.loc[i, f"dev2_{k}"] = m[k]
        cn = f"IF|{rw.run}|b12|nll"
        if S.has(cn):
            R.loc[i, "dev2_dnll_nllsel"] = S.diff(cn, FULL)["diff"]
    R["arm"] = [arm_key(r) for r in R.itertuples()]
    R.to_csv(OUT / "runs.csv", index=False)
    # ---- arms (seed-averaged per document)
    arms = []
    for arm, g in R[R.has_dev2].groupby("arm"):
        m = lm_row(S, list(g.cfg))
        per = [S.diff(c, FULL)["diff"] for c in g.cfg]
        arms.append({"arm": arm, "family": g.family.iloc[0], "r": g.r.iloc[0], "budget": g.budget.iloc[0], "tag": g.tag.iloc[0],
                     "n_seeds": len(g), "seeds": sorted(g.seed), "seed_sd_dnll": float(np.std(per, ddof=1)) if len(per) > 1 else None,
                     "n_trainable": int(g.n_trainable.iloc[0]), "dof": int(g.dof.iloc[0]),
                     "best_kl_step_mean": float(g.best_kl_step.mean()), "any_saturation_unproven": bool(g.saturation_unproven.any()),
                     "gpu_h_mean": float(g.gpu_h_share.mean()), **m})
    A = pd.DataFrame(arms).sort_values(["r", "dnll"])
    A.to_csv(OUT / "arms.csv", index=False)
    refs = {}
    for c in sorted(S.piv["nll"].columns):
        if c.startswith(("IF|v1", "BN|pca")):
            refs[c] = lm_row(S, c)
    base = {"full3": lm_row(S, FULL3), "static_D": S.lm(STATIC)["D"]}
    # ---- Stage 10 (r128 and r32): T* among T1–T3 (both LR arms) by dev2 ΔNLL; pre-registered = v1lr arms only
    st10 = {}
    for r in (32, 128):
        cand = A[(A.family == "M1") & (A.r == r)]
        t0 = cand[(cand.budget == "T0")]
        if t0.empty:
            continue
        t0arm = t0.arm.iloc[0]
        rec = {"T0": t0arm, "arms": cand.set_index("arm")[["dnll", "kl", "R", "dnll_vs3", "n_seeds", "best_kl_step_mean",
                                                            "any_saturation_unproven"]].to_dict("index")}
        pre = cand[(cand.budget != "T0") & (cand.tag == "v1lr")]
        allc = cand[(cand.budget != "T0") & cand.tag.isin(["", "v1lr"])]     # T1–T3 arms only (no P1 continuation)
        for nm, sub in (("prereg", pre), ("any_arm", allc)):
            if sub.empty:
                continue
            best = sub.sort_values("dnll").arm.iloc[0]
            b_runs = dict(zip(R[R.arm == t0arm].seed, R[R.arm == t0arm].cfg))
            n_runs = dict(zip(R[R.arm == best].seed, R[R.arm == best].cfg))
            rec[nm] = {"T_star": best, **reduction(S, list(b_runs.values()), list(n_runs.values())),
                       "per_seed_gain": per_seed_signs(S, b_runs, n_runs)}
        st10[f"r{r}"] = rec
    # ---- Stage 11: same rank, same budget comparisons vs M1 (tuned-LR arm) and parameter-matched check
    st11 = {}
    for r in sorted(A.r.unique()):
        for bud in ("T2", "T3"):
            m1 = A[(A.family == "M1") & (A.r == r) & (A.budget == bud) & (A.tag == "")]
            if m1.empty:
                continue
            m1arm = m1.arm.iloc[0]
            m1runs = dict(zip(R[R.arm == m1arm].seed, R[R.arm == m1arm].cfg))
            rec = {"M1": m1arm, "M1_dnll": float(m1.dnll.iloc[0])}
            for fam in ("M2g", "M2d", "M3a", "M3", "M4", "M5", "M6"):
                x = A[(A.family == fam) & (A.r == r) & (A.budget == bud) & (A.tag == "")]
                if x.empty:
                    continue
                xarm = x.arm.iloc[0]
                xruns = dict(zip(R[R.arm == xarm].seed, R[R.arm == xarm].cfg))
                rec[fam] = {"arm": xarm, "dnll": float(x.dnll.iloc[0]), "n_seeds": int(x.n_seeds.iloc[0]),
                            **reduction(S, [m1runs[s] for s in sorted(m1runs) if s in xruns], [xruns[s] for s in sorted(xruns) if s in m1runs]),
                            "per_seed_gain": per_seed_signs(S, m1runs, xruns)}
            # decision-C quantities (G_X = Δ_M1 − Δ_X)
            if "M3" in rec:
                g3 = rec["M3"]["abs_diff"]
                g2 = max([rec[f]["abs_diff"] for f in ("M2g", "M2d") if f in rec] or [np.nan])
                rec["C"] = {"G_M3": g3, "G_M2best": g2, "G_M2_over_G_M3": g2 / g3 if g3 else None}
                m2b = max([f for f in ("M2g", "M2d") if f in rec], key=lambda f: rec[f]["abs_diff"], default=None)
                if m2b:
                    a2 = A[A.arm == rec[m2b]["arm"]]
                    r2 = dict(zip(R[R.arm == rec[m2b]["arm"]].seed, R[R.arm == rec[m2b]["arm"]].cfg))
                    r3 = dict(zip(R[R.arm == rec["M3"]["arm"]].seed, R[R.arm == rec["M3"]["arm"]].cfg))
                    ss = sorted(set(r2) & set(r3))
                    rec["C"]["M3_minus_M2best"] = S.diff([r3[s] for s in ss], [r2[s] for s in ss])
                    rec["C"]["M2best"] = m2b
                    del a2
            st11[f"r{r}_{bud}"] = rec
    # parameter-matched: M3 r64 vs M1 r128 (same budget), positive = M3 r64 better
    pm = {}
    for bud in ("T2", "T3"):
        a3 = R[(R.family == "M3") & (R.r == 64) & (R.budget == bud) & (R.tag == "") & R.has_dev2]
        a1 = R[(R.family == "M1") & (R.r == 128) & (R.budget == bud) & (R.tag == "") & R.has_dev2]
        if len(a3) and len(a1):
            ss = sorted(set(a3.seed) & set(a1.seed))
            pm[bud] = {"seeds": ss, "M1r128_minus_M3r64": S.diff(list(a1[a1.seed.isin(ss)].cfg), list(a3[a3.seed.isin(ss)].cfg)),
                       "params": {"M1r128": int(a1.n_trainable.iloc[0]), "M3r64": int(a3.n_trainable.iloc[0])}}
    st11["param_matched"] = pm
    # ---- P1 variants (seed 0, T2): eligibility for confirmation per plan §13 A7
    p1 = {}
    m3 = R[(R.arm == "M3-r128-T2") & (R.seed == 0) & R.has_dev2]
    if len(m3):
        m3cfg = m3.cfg.iloc[0]
        for arm, a_ in A.set_index("arm").iterrows():
            if not (a_.family in ("M4", "M5", "M6", "M1const", "M1loop", "M1tok") or a_.tag in ("fromM1", "cont")):
                continue
            rr = R[(R.arm == arm) & (R.seed == 0) & R.has_dev2]
            if rr.empty:
                continue
            d = S.diff(m3cfg, rr.cfg.iloc[0])          # > 0: the variant is better than M3
            p1[arm] = {"dnll": float(a_.dnll), "kl": float(a_.kl), "n_trainable": int(rr.n_trainable.iloc[0]),
                       "M3_minus_variant": d,
                       # A7: same budget as M3-T2 only; warm start (2000 cumulative steps) is compared with M1-continued
                       "eligible": bool(d["lo"] > 0 and a_.tag not in ("cont", "fromM1"))}
        if "M3-r128-T2-fromM1" in p1 and "M1-r128-T2-cont" in p1:
            c = R[(R.arm == "M1-r128-T2-cont") & (R.seed == 0)].cfg.iloc[0]
            w = R[(R.arm == "M3-r128-T2-fromM1") & (R.seed == 0)].cfg.iloc[0]
            p1["warm_start_vs_continued"] = {"M1cont_minus_M3fromM1": S.diff(c, w), "cumulative_steps": 2000}
    st11["P1"] = p1
    write_json(OUT / "stage10.json", {"stage10": st10, "base": base, "refs": refs})
    write_json(OUT / "stage11.json", st11)
    print(A[["arm", "n_seeds", "dnll", "R", "kl", "dnll_vs3", "best_kl_step_mean", "any_saturation_unproven"]].round(4).to_string())
    print(json.dumps(st10, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
