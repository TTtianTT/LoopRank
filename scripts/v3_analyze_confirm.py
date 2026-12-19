"""Pilot v3 confirmation analysis (CPU): confirm3 / cross3 tables, seed tables, pre-registered Decisions A–F
(PILOT_V3_PLAN.md §13–§14) applied mechanically, Stage 19 (E), downstream (§12) and efficiency (F).

Statistics: paired document bootstrap (B = 2000) on seed-averaged per-document NLL (document-sampling uncertainty
only) + per-seed point estimates with the 3/3 direction rule (training randomness).

Outputs: results/pilot_v3/analysis/confirm.json, decisions.json, confirm_table.csv
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looprank.pretrain.stats3 import RES3, boot_weights, ci, dump, mean_nll, paired, r_depth, residual_reduction  # noqa: E402

AN = RES3 / "analysis"
SEEDS = (0, 1, 2)
SETS = ("confirm3", "cross3")                 # confirmatory sets: the only ones used by Decisions A–F
TABLE_SETS = ("dev3",) + SETS                # dev3 = selection set (Stage 18 runs), tables / comparisons only, exploratory
# code-path test only (--test): decisions computed on dev3 with the screening-stage interventions; outputs go to
# analysis/test_dev3_*.json and are never used for any decision
TEST = "--test" in sys.argv
if TEST:
    SETS, TABLE_SETS = ("dev3",), ("dev3",)
IV_DIR, IV_SET = (RES3 / "screen" / "interventions", "dev3") if TEST else (RES3 / "confirm" / "interventions", "confirm3")
OUT_PREFIX = "test_dev3_" if TEST else ""
DS_STAGE = "screen" if TEST else "confirm"
PRIM, CROSS = SETS[0], SETS[-1]               # confirm3 (primary), cross3 (cross-corpus)
CFGS = ["A4", "A3", "A3-FM", "A2", "B16", "B64", "B256", "C64", "D64", "P1-r64", "P2-r64", "P5-B64"]
FZ = json.loads((ROOT / "configs" / "pilot_v3" / "confirm.json").read_text())
CHANCE = {"blimp": 0.5, "piqa": 0.5, "arc_easy": 0.25, "hellaswag": 0.25, "lambada": 0.01}


def load(name, set_):
    p = (RES3 / "s18" / name / "perdoc_dev3_final.npz") if set_ == "dev3" else (RES3 / "confirm" / name / f"perdoc_{set_}_final.npz")
    if not p.exists():
        return None
    z = np.load(p)
    return z["nll_doc"], z["ntok_doc"]


def per_seed(cfg, set_):
    out = {}
    for s in SEEDS:
        r = load(f"{cfg}-s{s}", set_)
        if r is not None:
            out[s] = r
    return out


def seedavg(d):
    return np.mean([v[0] for v in d.values()], 0), next(iter(d.values()))[1]


def cmp(ref, x, set_, W):
    """x vs ref (Δ = L_x − L_ref). seed-averaged bootstrap + per-seed points over the common seeds."""
    R, X = per_seed(ref, set_), per_seed(x, set_)
    common = sorted(set(R) & set(X))
    if not common:
        return None
    Ra, nt = seedavg({s: R[s] for s in common})
    Xa, _ = seedavg({s: X[s] for s in common})
    sa = paired(Ra, Xa, nt, W)
    ps = {s: {"dnll": mean_nll(X[s][0], nt) - mean_nll(R[s][0], nt)} for s in common}
    for s in common:
        ps[s]["rel_ppl"] = float(np.expm1(ps[s]["dnll"]))
    d = np.array([ps[s]["dnll"] for s in common])
    return {"seeds": common, "seedavg": sa, "per_seed": ps, "seed_mean_dnll": float(d.mean()),
            "seed_sd_dnll": float(d.std(ddof=1)) if len(d) > 1 else None, "n_x_better": int((d < 0).sum()),
            "n_x_worse": int((d > 0).sum())}


def interv(name, set_=None):
    p = IV_DIR / f"{name}__{set_ or IV_SET}.json"
    return json.loads(p.read_text()) if p.exists() else None


def state_used(cfg):
    rec = {}
    for s in SEEDS:
        iv = interv(f"{cfg}-s{s}")
        if iv is None:
            continue
        D = iv["summary"]["D_state"]
        rec[s] = {"D_state": D["value"], "ci": D["ci"], "used": bool(D["ci"][0] > 0 and D["value"] >= 0.01)}
    return {"per_seed": rec, "all_used": bool(rec) and len(rec) == len(SEEDS) and all(v["used"] for v in rec.values())}


def e_class(summ):
    D = summ["D_state"]
    s1 = summ["S1_zero|both"]["dnll_ci"][0] > 0
    s5 = summ["S5_shuffle|both"]["dnll_ci"][0] > 0
    rsh = summ["R_S5_shuffle"]["value"]
    recs = {k: summ[f"Rec_{k}"]["value"] for k in ("S2_global_mean", "S3_pos_mean", "S4_loop_mean")}
    rmax = max(recs.values())
    interpretable = D["ci"][0] > 0.01
    if not interpretable:
        cls = "not_interpretable (D_state CI lower <= 0.01)"
    elif s1 and s5 and rsh >= 0.5 and rmax < 0.5:
        cls = "input_specific"
    elif rmax >= 0.8:
        cls = "control_signal"
    else:
        cls = "mixed"
    return {"class": cls, "S1_sig": s1, "S5_sig": s5, "R_shuffle": rsh, "Rec": recs, "Rec_max": rmax,
            "D_state": D["value"], "D_state_ci": D["ci"],
            "R_same_token": summ["R_S9_same_token"]["value"], "R_earlier_pos": summ["R_S6_earlier_pos"]["value"],
            "R_norm_random": summ["R_S8_norm_random"]["value"]}


def main():
    avail = [s for s in TABLE_SETS if load("A4-s0", s) is not None]
    nd = {s: len(load("A4-s0", s)[1]) for s in avail}
    W = {s: boot_weights(nd[s]) for s in avail}
    print("sets with data:", avail, flush=True)
    table, comps = {}, {}
    for set_ in avail:
        for c in CFGS + ["A4lr6e-4", "B64lr6e-4"]:
            d = per_seed(c, set_)
            if not d:
                continue
            a, nt = seedavg(d)
            table.setdefault(c, {})[set_] = {"seedavg_nll": mean_nll(a, nt), "per_seed_nll": {s: mean_nll(v[0], v[1]) for s, v in d.items()},
                                             "seed_mean": float(np.mean([mean_nll(v[0], v[1]) for v in d.values()])),
                                             "seed_sd": float(np.std([mean_nll(v[0], v[1]) for v in d.values()], ddof=1)) if len(d) > 1 else None,
                                             "n_seeds": len(d)}
        for ref in ("A4", "A3", "A3-FM", "B64"):
            for c in CFGS:
                if c != ref:
                    r = cmp(ref, c, set_, W[set_])
                    if r:
                        comps[f"{set_}|{c}_vs_{ref}"] = r
        for a, b in (("A4lr6e-4", "B64lr6e-4"), ("A4", "A4lr6e-4"), ("B64", "B64lr6e-4")):
            r = cmp(a, b, set_, W[set_])
            if r:
                comps[f"{set_}|{b}_vs_{a}"] = r
    dec = {}
    # ---------------------------------------------------------------- A: joint vs post-hoc (r = 64)
    A = {}
    for set_ in SETS:
        for post in ("P2-r64", "P1-r64"):
            d4, dp, dr = per_seed("A4", set_), per_seed(post, set_), per_seed("B64", set_)
            common = sorted(set(d4) & set(dp) & set(dr))
            if not common:
                continue
            a4, nt = seedavg({s: d4[s] for s in common})
            ap, _ = seedavg({s: dp[s] for s in common})
            ar, _ = seedavg({s: dr[s] for s in common})
            red = residual_reduction(a4, ap, ar, nt, W[set_])
            diff = paired(ar, ap, nt, W[set_])        # L_p − L_r
            pss = {s: 1 - (mean_nll(dr[s][0], nt) - mean_nll(d4[s][0], nt)) / (mean_nll(dp[s][0], nt) - mean_nll(d4[s][0], nt))
                   for s in common}
            n_ok = sum(v >= 0.30 for v in pss.values())
            n_dir = sum(mean_nll(dp[s][0], nt) - mean_nll(dr[s][0], nt) > 0 for s in common)
            conf = red["ci"][0] >= 0.30 and diff["dnll_ci"][0] > 0 and n_ok == len(SEEDS) and len(common) == len(SEEDS)
            pt = red["value"] >= 0.30 and diff["dnll_ci"][0] > 0 and n_ok == len(SEEDS)
            A[f"{set_}|{post}"] = {"reduction": red, "Lp_minus_Lr": {"dnll": diff["dnll"], "ci": diff["dnll_ci"]},
                                   "per_seed_reduction": pss, "n_seeds_reduction_ge_30": n_ok, "n_seeds_Lp_gt_Lr": n_dir,
                                   "L4_minus_Lr_abs": mean_nll(a4, nt) - mean_nll(ar, nt),
                                   "verdict": "CONFIRMED" if conf else ("POINT_LEVEL" if pt else "NOT_SUPPORTED")}
    dec["A"] = A
    # ---------------------------------------------------------------- B: narrow recurrence feasibility
    B = {"A4_vs_A3": {s: comps.get(f"{s}|A4_vs_A3") and {"dnll": comps[f'{s}|A4_vs_A3']['seedavg']['dnll'],
                                                          "ci": comps[f'{s}|A4_vs_A3']['seedavg']['dnll_ci'],
                                                          "n_A4_better": comps[f'{s}|A4_vs_A3']['n_x_better']} for s in SETS}}
    for r in (16, 64):
        cfg = f"B{r}"
        su = state_used(cfg)
        rc, rx = comps.get(f"{PRIM}|{cfg}_vs_A4"), comps.get(f"{CROSS}|{cfg}_vs_A4")
        v3 = comps.get(f"{PRIM}|{cfg}_vs_A3")
        if not (rc and rx and v3):
            continue

        def rel_ok(c, thr):
            return {"point": c["seedavg"]["rel_ppl"] <= thr, "ci_upper": c["seedavg"]["rel_ppl_ci"][1] <= thr,
                    "seeds": sum(c["per_seed"][s]["rel_ppl"] <= thr for s in c["per_seed"])}
        sg_c, sg_x = rel_ok(rc, 0.01), rel_ok(rx, 0.01)
        go_c = rel_ok(rc, 0.03)
        better_a3 = v3["seedavg"]["dnll_ci"][1] < 0 and v3["n_x_better"] == len(SEEDS)
        strong_conf = r <= 64 and sg_c["ci_upper"] and sg_x["ci_upper"] and sg_c["seeds"] == 3 and sg_x["seeds"] == 3 and su["all_used"]
        strong_pt = r <= 64 and sg_c["point"] and sg_x["point"] and sg_c["seeds"] == 3 and sg_x["seeds"] == 3 and su["all_used"]
        go_conf = r <= 128 and go_c["ci_upper"] and go_c["seeds"] == 3 and better_a3 and su["all_used"]
        go_pt = r <= 128 and go_c["point"] and go_c["seeds"] == 3 and better_a3 and su["all_used"]
        B[cfg] = {"relppl_vs_A4_confirm3": rc["seedavg"]["rel_ppl"], "relppl_ci_confirm3": rc["seedavg"]["rel_ppl_ci"],
                  "relppl_vs_A4_cross3": rx["seedavg"]["rel_ppl"], "relppl_ci_cross3": rx["seedavg"]["rel_ppl_ci"],
                  "per_seed_relppl_confirm3": {s: v["rel_ppl"] for s, v in rc["per_seed"].items()},
                  "per_seed_relppl_cross3": {s: v["rel_ppl"] for s, v in rx["per_seed"].items()},
                  "vs_A3_confirm3": {"dnll": v3["seedavg"]["dnll"], "ci": v3["seedavg"]["dnll_ci"], "n_better": v3["n_x_better"]},
                  "state_used": su,
                  "verdict": ("STRONG_GO_CONFIRMED" if strong_conf else "STRONG_GO_POINT_LEVEL" if strong_pt else
                              "GO_CONFIRMED" if go_conf else "GO_POINT_LEVEL" if go_pt else "NO_GO")}
    # R_depth = (L3 − Lr) / (L3 − L4), only interpretable when the L3 − L4 CI lower bound > 0 (§14); Gap3 = Lr − L3
    depth = {}
    for set_ in SETS:
        d4, d3 = per_seed("A4", set_), per_seed("A3", set_)
        for cfg in ("B16", "B64", "B256", "C64", "D64"):
            dr = per_seed(cfg, set_)
            common = sorted(set(d4) & set(d3) & set(dr))
            if not common:
                continue
            a4, nt = seedavg({s: d4[s] for s in common})
            a3, _ = seedavg({s: d3[s] for s in common})
            ar, _ = seedavg({s: dr[s] for s in common})
            rd = r_depth(a4, a3, ar, nt, W[set_])
            g3 = paired(a3, ar, nt, W[set_])
            depth[f"{set_}|{cfg}"] = {"R_depth": rd, "R_depth_note": None if rd["interpretable"] else
                                      "L3 - L4 CI lower bound <= 0: not stably interpretable (§14)",
                                      "Gap3_Lr_minus_L3": {"dnll": g3["dnll"], "ci": g3["dnll_ci"]}}
    B["R_depth_Gap3"] = depth
    dec["B"] = B
    # ---------------------------------------------------------------- C: adaptive gating (C64 vs B64)
    C = {}
    for set_ in SETS:
        c = comps.get(f"{set_}|C64_vs_B64")
        if c:
            ok = c["seedavg"]["dnll_ci"][1] < 0 and c["n_x_better"] == len(SEEDS)
            C[set_] = {"dnll_C_minus_B": c["seedavg"]["dnll"], "ci": c["seedavg"]["dnll_ci"], "rel_ppl": c["seedavg"]["rel_ppl"],
                       "n_C_better": c["n_x_better"], "per_seed": c["per_seed"], "C_better_than_B": ok}
    C["C64_vs_C64const"] = "not in Stage 18 (R3 rule); screening only (exploratory): see analysis/screen.json pairs"
    C["verdict"] = "PARTIAL_AT_MOST" if C.get(PRIM, {}).get("C_better_than_B") else "NOT_SUPPORTED"
    dec["C"] = C
    # ---------------------------------------------------------------- D: learned subspace (D64 vs B64)
    D = {}
    for set_ in SETS:
        c = comps.get(f"{set_}|D64_vs_B64")
        if c:
            ci90 = c["seedavg"]["rel_ppl_ci90"]
            eq = ci90[0] >= -0.01 and ci90[1] <= 0.01
            nec = c["seedavg"]["rel_ppl_ci"][0] > 0.01 and c["n_x_worse"] == len(SEEDS)
            D[set_] = {"relppl_D_vs_B": c["seedavg"]["rel_ppl"], "ci95": c["seedavg"]["rel_ppl_ci"], "ci90": ci90,
                       "per_seed": {s: v["rel_ppl"] for s, v in c["per_seed"].items()}, "n_B_better": c["n_x_worse"],
                       "verdict": "EQUIVALENT" if eq else ("LEARNED_NECESSARY" if nec else "INCONCLUSIVE")}
    dec["D"] = D
    # ---------------------------------------------------------------- E: input-specific dynamic information
    E = {}
    for cfg in ("B64", "C64", "D64", "B16", "B256"):
        rec = {}
        for s in SEEDS:
            iv = interv(f"{cfg}-s{s}")
            if iv:
                rec[s] = e_class(iv["summary"])
        if rec:
            cls = {v["class"] for v in rec.values()}
            classes = ",".join(v["class"] for _, v in sorted(rec.items()))
            if len(rec) < len(SEEDS):
                verdict = f"INCOMPLETE ({len(rec)} of {len(SEEDS)} seeds): {classes}"
            elif len(cls) == 1:
                verdict = cls.pop()
            else:
                verdict = "INCONSISTENT_ACROSS_SEEDS: " + classes
            E[cfg] = {"per_seed": rec, "role": "decision" if cfg in ("B64", "C64") else "exploratory", "verdict": verdict}
    dec["E"] = E
    # ---------------------------------------------------------------- F: efficiency
    F = {"equal_flops_vs_A3FM": {}}
    for cfg in ("B64", "C64", "D64", "B16", "B256", "A4"):
        for set_ in SETS:
            c = comps.get(f"{set_}|{cfg}_vs_A3-FM")
            if c:
                F["equal_flops_vs_A3FM"][f"{set_}|{cfg}"] = {
                    "dnll": c["seedavg"]["dnll"], "ci": c["seedavg"]["dnll_ci"], "n_better": c["n_x_better"],
                    "advantage": bool(c["seedavg"]["dnll_ci"][1] < 0 and c["n_x_better"] == len(SEEDS))}
    gpu = {}
    for cfg in ("A4", "A3", "A3-FM", "A2", "B16", "B64", "B256", "C64", "D64"):
        v = []
        for s in SEEDS:
            p = RES3 / "s18" / f"{cfg}-s{s}" / "summary.json"
            if p.exists():
                sm = json.loads(p.read_text())
                v.append({"train_gpu_h": sm["train_s"] / 3600, "wall_gpu_h": sm["wall_s"] / 3600,
                          "tokens_per_s": sm["tokens_per_s_train"], "peak_mem_gb": sm["peak_mem_gb"],
                          "train_flops": sm["train_flops_total"], "tokens": sm["tokens_seen"]})
        if v:
            gpu[cfg] = {k: float(np.mean([x[k] for x in v])) for k in v[0]} | {"n": len(v)}
    F["training_cost"] = gpu
    eff = RES3 / "confirm" / "efficiency.json"
    F["benchmark"] = json.loads(eff.read_text()) if eff.exists() else None
    # only rule-selected low-rank models count (R3: B256 is exploratory and does not enter Decisions A–G)
    F["verdict_equal_flops"] = any(F["equal_flops_vs_A3FM"].get(f"{PRIM}|{c}", {}).get("advantage", False)
                                   for c in ("B64", "C64", "D64", "B16"))
    F["exploratory_B256_equal_flops_advantage"] = F["equal_flops_vs_A3FM"].get(f"{PRIM}|B256", {}).get("advantage")
    dec["F"] = F
    # ---------------------------------------------------------------- downstream
    ds = {}
    dd = RES3 / DS_STAGE / "downstream"
    cache = ROOT / "cache" / "pilot_v3" / "downstream"
    for cfg in ("A4", "A3", "A3-FM", "A2", "B16", "B64", "B256", "C64", "D64"):
        per = {}
        for s in SEEDS:
            p = dd / f"{cfg}-s{s}.json"
            if p.exists():
                per[s] = json.loads(p.read_text())["results"]
        if not per:
            continue
        rec = {}
        for task in CHANCE:
            key = "acc_norm" if task in ("piqa", "arc_easy", "hellaswag") else "acc"
            vals = [per[s][task][key] for s in per if task in per[s]]
            items = []
            for s in per:
                z = cache / f"{DS_STAGE}__{cfg}-s{s}.npz"
                if z.exists():
                    a = np.load(z)[task]
                    items.append(a[:, 1] if key == "acc_norm" else a[:, 0])
            if items:
                m = np.mean(items, 0)
                Wi = boot_weights(len(m))
                bs = (Wi @ m) / Wi.sum(1)
                lo, hi = ci(bs)
                rec[task] = {"metric": key, "per_seed": vals, "mean": float(m.mean()), "ci": [lo, hi], "chance": CHANCE[task],
                             "above_chance": bool(lo > CHANCE[task])}
        ds[cfg] = rec
    # paired item bootstrap B64 vs A4 and B64 vs A3 per task
    pairs = {}
    for a, b in (("A4", "B64"), ("A3", "B64"), ("B64", "C64"), ("B64", "D64"), ("A3-FM", "B64")):
        for task in CHANCE:
            key_i = 1 if task in ("piqa", "arc_easy", "hellaswag") else 0
            ia, ib = [], []
            for s in SEEDS:
                za, zb = cache / f"{DS_STAGE}__{a}-s{s}.npz", cache / f"{DS_STAGE}__{b}-s{s}.npz"
                if za.exists() and zb.exists():
                    ia.append(np.load(za)[task][:, key_i])
                    ib.append(np.load(zb)[task][:, key_i])
            if ia:
                dlt = np.mean(ib, 0) - np.mean(ia, 0)
                Wi = boot_weights(len(dlt))
                pairs[f"{task}|{b}_minus_{a}"] = {"delta": float(dlt.mean()), "ci": ci((Wi @ dlt) / Wi.sum(1)), "n_seeds": len(ia)}
    ds["_pairs"] = pairs
    dump({"table": table, "comparisons": comps, "n_docs": nd, "downstream": ds}, AN / f"{OUT_PREFIX}confirm.json")
    dump(dec, AN / f"{OUT_PREFIX}decisions.json")
    with open(AN / f"{OUT_PREFIX}confirm_table.csv", "w") as f:
        f.write("config,set,n_seeds,seedavg_nll,seedavg_ppl,seed_mean_nll,seed_sd_nll,relppl_vs_A4,relppl_lo,relppl_hi,"
                "n_better_than_A4,dnll_vs_A3,dnll_vs_A3_lo,dnll_vs_A3_hi,n_better_than_A3\n")
        for c, sets in table.items():
            for set_, row in sets.items():
                v4 = comps.get(f"{set_}|{c}_vs_A4")
                v3 = comps.get(f"{set_}|{c}_vs_A3")
                f.write(f"{c},{set_},{row['n_seeds']},{row['seedavg_nll']:.5f},{np.exp(row['seedavg_nll']):.3f},"
                        f"{row['seed_mean']:.5f},{(row['seed_sd'] or 0):.5f},"
                        + (f"{v4['seedavg']['rel_ppl']:.5f},{v4['seedavg']['rel_ppl_ci'][0]:.5f},{v4['seedavg']['rel_ppl_ci'][1]:.5f},{v4['n_x_better']},"
                           if v4 else ",,,,")
                        + (f"{v3['seedavg']['dnll']:.5f},{v3['seedavg']['dnll_ci'][0]:.5f},{v3['seedavg']['dnll_ci'][1]:.5f},{v3['n_x_better']}"
                           if v3 else ",,,") + "\n")
    print(open(AN / f"{OUT_PREFIX}confirm_table.csv").read())
    print(json.dumps({k: (v.get("verdict") if isinstance(v, dict) and "verdict" in v else
                          {kk: (vv.get("verdict") if isinstance(vv, dict) else vv) for kk, vv in v.items()} if isinstance(v, dict) else v)
                      for k, v in dec.items() if k != "F"}, indent=1, default=str))
    print("F equal-FLOPs:", json.dumps(dec["F"]["equal_flops_vs_A3FM"], indent=0, default=str)[:3000])


if __name__ == "__main__":
    main()
