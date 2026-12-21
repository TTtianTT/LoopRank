"""Stage 32 analysis (CPU): probes and donor interventions -> Decision E (PILOT_V5_PLAN.md §10, §11.2 E, R2).

Inputs  results/pilot_v5/<probe dir>/<model>_probe.json, <model>_probe_correct.npz   (scripts/v5_mechanism.py probe)
        results/pilot_v5/<donor dir>/<model>_donor.npz, donor_design.json              (scripts/v5_mechanism.py donor)
Output  results/pilot_v5/analysis/mechanism.json

Primary readout = x2 (R2a). Gaps: lexical = static − dynamic on P1, P2; contextual = dynamic − static on P3, P6_kw.
Each gap is compared with the A4 random-split gap of the same seed on the same test samples (difference in
differences, doc-paired bootstrap, B = 2000). E-criteria per PLAN §11.2: three 3B seeds same direction, CI excludes 0,
and exceeds the A4 control.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looprank.stats import boot_weights, ci  # noqa: E402

RES5 = ROOT / "results" / "pilot_v5"
B = 2000


def load_corr(d, name):
    p = d / f"{name}_probe_correct.npz"
    return dict(np.load(p)) if p.exists() else None


def doc_index(docs):
    u, inv = np.unique(docs, return_inverse=True)
    return inv, len(u)


def boot_mean_diff(c1, c2, docs, W=None):
    """mean(c1) − mean(c2) over the same samples (doc-clustered bootstrap); c1, c2 float arrays."""
    inv, nd = doc_index(docs)
    s1 = np.bincount(inv, weights=c1, minlength=nd)
    s2 = np.bincount(inv, weights=c2, minlength=nd)
    n = np.bincount(inv, minlength=nd).astype(float)
    if W is None:
        W = boot_weights(nd, B)
    pt = (s1.sum() - s2.sum()) / n.sum()
    bs = (W @ s1 - W @ s2) / (W @ n)
    lo, hi = ci(bs)
    return {"diff": float(pt), "ci": [lo, hi], "p_two_sided": float(2 * min((bs <= 0).mean(), (bs >= 0).mean()))}


def gaps(corr_m, corr_a4, task, stage, docs, sign=1):
    """sign=+1: static − dynamic (lexical); sign=−1: dynamic − static (contextual). Returns gap, A4 control, DiD."""
    k = lambda st, g: f"{task}|{st}|{g}"  # noqa: E731
    if k(stage, "static") not in corr_m:
        return None
    s = corr_m[k(stage, "static")].astype(float)
    dyn = corr_m[k(stage, "dynamic")].astype(float)
    out = {"acc_static": float(s.mean()), "acc_dynamic": float(dyn.mean()),
           "gap": boot_mean_diff(s, dyn, docs) if sign > 0 else boot_mean_diff(dyn, s, docs)}
    ra = corr_m[k(stage, "rand_a")].astype(float)
    rb = corr_m[k(stage, "rand_b")].astype(float)
    out["same_model_random_gap"] = boot_mean_diff(ra, rb, docs) if sign > 0 else boot_mean_diff(rb, ra, docs)
    if corr_a4 is not None:
        st_a4 = {"x1": "y1", "x2": "y2"}.get(stage, stage)
        a = corr_a4[k(st_a4, "rand_a")].astype(float)
        b = corr_a4[k(st_a4, "rand_b")].astype(float)
        g_m = (s - dyn) if sign > 0 else (dyn - s)
        g_a = (a - b) if sign > 0 else (b - a)
        out["a4_random_gap"] = boot_mean_diff(a, b, docs) if sign > 0 else boot_mean_diff(b, a, docs)
        out["did_vs_a4"] = boot_mean_diff(g_m, g_a, docs)
    return out


def regression(arr, design, group, docs_rec):
    """ΔNLL_pos ~ same + sim + same×sim + log(raw norm) + position-bucket FE; doc bootstrap of the coefficients."""
    n = len(design)
    rows_y, rows_X, rows_doc = [], [], []
    pb = np.array([r["p"] // 64 for r in design])
    for dk, same, sim in (("D1", 1, 1), ("D2", 1, 0), ("D3", 0, 1), ("D4", 0, 0)):
        y = arr[f"{dk}|{group}|dnll_pos"]
        lr = np.log(arr[f"{dk}|{group}|pert_raw"] + 1e-6)
        X = np.column_stack([np.full(n, same), np.full(n, sim), np.full(n, same * sim), lr,
                             *(pb == b for b in range(8))]).astype(float)
        rows_y.append(y)
        rows_X.append(X)
        rows_doc.append(docs_rec)
    y, X, dd = np.concatenate(rows_y), np.concatenate(rows_X), np.concatenate(rows_doc)
    X = X[:, [c for c in range(X.shape[1]) if X[:, c].std() > 0 or c >= 4]]
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    inv, nd = doc_index(dd)
    rng = np.random.default_rng(5)
    bs = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, nd, nd), minlength=nd)[inv].astype(float)
        sw = np.sqrt(w)
        bs.append(np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0][:4])
    bs = np.array(bs)
    names = ["same", "sim", "same_x_sim", "log_pert_raw"]
    return {nm: {"coef": float(beta[i]), "ci": list(ci(bs[:, i]))} for i, nm in enumerate(names)}, bs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-dir", default="mechanism/probe")
    ap.add_argument("--donor-dir", default="mechanism/donor")
    ap.add_argument("--seeds", default="3,4,5")
    ap.add_argument("--main", default="S256", help="model family judged for Decision E")
    ap.add_argument("--others", default="B256,R3,O0,O50")
    ap.add_argument("--out", default="mechanism.json", help="file name under results/pilot_v5/analysis/")
    a = ap.parse_args()
    pd_ = RES5 / a.probe_dir
    seeds = [int(s) for s in a.seeds.split(",")]
    out = {"note": "primary readout x2 (PLAN R2a); all other stages exploratory", "probe": {}, "donor": {}, "decision_E": {}}
    fams = [a.main] + [f for f in a.others.split(",") if f]
    STG = ["b", "y1", "x1", "y2", "x2", "h4"]
    for fam in fams + ["A4"]:
        for s in seeds:
            nm = f"{fam}-s{s}"
            j = pd_ / f"{nm}_probe.json"
            if not j.exists():
                continue
            pj = json.loads(j.read_text())
            out["probe"].setdefault(nm, {"acc": {t: v["fits"] for t, v in pj["tasks"].items()},
                                         "sense": pj.get("sense", {})})
    for fam in fams:
        for s in seeds:
            nm = f"{fam}-s{s}"
            cm, ca = load_corr(pd_, nm), load_corr(pd_, f"A4-s{s}")
            if cm is None:
                continue
            e = {}
            for task, sign in (("P1_cur", 1), ("P2_prev", 1), ("P3_next", -1), ("P6_kw", -1)):
                dk = f"META|{task}|doc" if task != "P6_kw" else None
                if task == "P6_kw":
                    lexj = json.loads((ROOT / "configs" / "pilot_v5" / "sense_lexicon.json").read_text())
                    smp = np.load(ROOT / lexj["samples_file"])
                    docs = smp["doc"]
                else:
                    docs = cm[dk]
                e[task] = {st: gaps(cm, ca, task, st, docs, sign) for st in STG}
            # interaction (R2c): (S − D)_P1 − (S − D)_P3 on the probe5 test docs (P1 and P3 test sets differ: bootstrap
            # both with the same document resampling weights)
            st = "x2"
            if f"P1_cur|{st}|static" in cm:
                d1, d3 = cm["META|P1_cur|doc"], cm["META|P3_next|doc"]
                alld = np.unique(np.concatenate([d1, d3]))
                W = boot_weights(len(alld), B)
                i1, i3 = np.searchsorted(alld, d1), np.searchsorted(alld, d3)

                def gm(task, ii):
                    sd = cm[f"{task}|{st}|static"].astype(float) - cm[f"{task}|{st}|dynamic"].astype(float)
                    s_ = np.bincount(ii, weights=sd, minlength=len(alld))
                    n_ = np.bincount(ii, minlength=len(alld)).astype(float)
                    return s_.sum() / n_.sum(), (W @ s_) / (W @ n_)
                p1, b1 = gm("P1_cur", i1)
                p3, b3 = gm("P3_next", i3)
                e["interaction_x2_P1_minus_P3"] = {"value": float(p1 - p3), "ci": list(ci(b1 - b3))}
            # depth-matched controls (PLAN R5, exploratory): in S256 the static channels at x2 are an exact copy of the
            # loop-1 output b, the dynamic channels of the loop-3 output. Compare each group with a random half of A4
            # at the SAME depth (A4 b for static, A4 y2 = h3 for dynamic) on the same probe test samples.
            if ca is not None:
                dm = {}
                for task in ("P1_cur", "P2_prev", "P3_next", "P6_kw"):
                    docs = (np.load(ROOT / json.loads((ROOT / "configs" / "pilot_v5" / "sense_lexicon.json").read_text())
                                    ["samples_file"])["doc"] if task == "P6_kw" else cm[f"META|{task}|doc"])
                    r = {}
                    for grp_, st_m, st_a in (("static", "x2", "b"), ("dynamic", "x2", "y2")):
                        km = f"{task}|{st_m}|{grp_}"
                        ka, kb = f"{task}|{st_a}|rand_a", f"{task}|{st_a}|rand_b"
                        if km in cm and ka in ca and kb in ca:
                            half = (ca[ka].astype(float) + ca[kb].astype(float)) / 2
                            r[f"{grp_}@x2_minus_A4_{st_a}_half"] = boot_mean_diff(cm[km].astype(float), half, docs)
                    dm[task] = r
                e["depth_matched"] = dm
            out["probe"].setdefault(nm, {})["gaps"] = e
    # ---- donor regressions
    dd = RES5 / a.donor_dir
    if (dd / "donor_design.json").exists():
        design, dmeta = json.loads((dd / "donor_design.json").read_text())
        from looprank.pretrain.data import EvalSet
        rec = EvalSet("confirm5")
        docs_rec = rec.doc_of[np.array([r["w"] for r in design])]
        for fam in fams + ["A4"]:
            for s in seeds:
                nm = f"{fam}-s{s}"
                p = dd / f"{nm}_donor.npz"
                if not p.exists():
                    continue
                arr = dict(np.load(p))
                groups = sorted({k.split("|")[1] for k in arr if "|" in k})
                r = {"mean_dnll_pos": {f"{dk}|{g}": float(arr[f"{dk}|{g}|dnll_pos"].mean()) for dk in ("D1", "D2", "D3", "D4")
                                       for g in groups},
                     "mean_pert_raw": {f"{dk}|{g}": float(arr[f"{dk}|{g}|pert_raw"].mean()) for dk in ("D1", "D2", "D3", "D4")
                                       for g in groups},
                     "regression": {}}
                bss = {}
                for g in groups:
                    r["regression"][g], bss[g] = regression(arr, design, g, docs_rec)
                out["donor"][nm] = r
    # ---- Decision E
    def three(fam, task, key, st="x2"):
        vals = []
        for s in seeds:
            g = out["probe"].get(f"{fam}-s{s}", {}).get("gaps", {}).get(task, {}).get(st)
            if g is None or key not in g:
                return None
            vals.append(g[key])
        return vals

    def holds(vals):
        return vals is not None and len(vals) == len(seeds) and all(v["diff"] > 0 and v["ci"][0] > 0 for v in vals)
    fam = a.main
    E = {}
    e1 = {t: {"gap": three(fam, t, "gap"), "did": three(fam, t, "did_vs_a4")} for t in ("P1_cur", "P2_prev")}
    E["E1_static_lexical"] = {"holds": all(holds(v["gap"]) and holds(v["did"]) for v in e1.values()), "detail": e1}
    base_ok = all(out["probe"].get(f"{fam}-s{s}", {}).get("sense", {}).get("base_capability_check", {}).get("passed", False)
                  for s in seeds)
    e2 = {t: {"gap": three(fam, t, "gap"), "did": three(fam, t, "did_vs_a4")} for t in ("P3_next", "P6_kw")}
    e2_tasks = ["P3_next", "P6_kw"] if base_ok else ["P3_next"]
    E["E2_dynamic_contextual"] = {"holds": all(holds(e2[t]["gap"]) and holds(e2[t]["did"]) for t in e2_tasks),
                                  "tasks_used": e2_tasks, "P6_base_capability_passed_all_seeds": base_ok, "detail": e2}
    don = [out["donor"].get(f"{fam}-s{s}", {}).get("regression", {}).get("static", {}).get("same") for s in seeds]
    don_a4 = [out["donor"].get(f"A4-s{s}", {}).get("regression", {}).get("rand_a", {}).get("same") for s in seeds]
    e3 = None
    if all(d is not None for d in don) and all(d is not None for d in don_a4):
        e3 = all(d["coef"] < 0 and d["ci"][1] < 0 for d in don) and all(d["coef"] < da["coef"] for d, da in zip(don, don_a4))
    E["E3_donor_robustness"] = {"holds": e3, "static_same_coef": don, "a4_rand_a_same_coef": don_a4,
                                "note": "comparison with A4 uses point estimates per seed (paired CI in the per-model "
                                        "regression outputs)"}
    inter = [out["probe"].get(f"{fam}-s{s}", {}).get("gaps", {}).get("interaction_x2_P1_minus_P3") for s in seeds]
    e4 = bool(E["E1_static_lexical"]["holds"] and E["E2_dynamic_contextual"]["holds"] and
              all(i is not None and i["ci"][0] > 0 for i in inter))
    E["E4_double_dissociation"] = {"holds": e4, "interaction": inter}
    out["decision_E"] = E
    (RES5 / "analysis").mkdir(parents=True, exist_ok=True)
    out["args"] = vars(a)
    (RES5 / "analysis" / a.out).write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v["holds"] for k, v in E.items()}, indent=1))


if __name__ == "__main__":
    main()
