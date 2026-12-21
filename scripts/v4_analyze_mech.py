"""Stage 25 mechanism analysis (CPU; PILOT_V4_PLAN.md §7, Decision F). Aggregates the frozen-checkpoint outputs of
scripts/v4_mechanism.py over seeds 3–5 (A4, B256, S256; 3B finals, and the 1B-token intermediate checkpoints for gradients).

Interventions are evaluated on confirm4 (statistics / donors from stat4). Uncertainty: paired document bootstrap
(B = 2000, the same weights for every contrast) on seed-averaged per-document NLL, plus the per-seed values; all Stage 25
results are Exploratory (post-hoc diagnostics; the pre-registered part is only the list of interventions and controls).

Inputs: results/pilot_v4/mech/<arch>-s<seed>_all.json, results/pilot_v4/mech_1b/<arch>-s<seed>_grads.json,
        cache/pilot_v4/mech/mech/<arch>-s<seed>_interv_perdoc.npz
Output: results/pilot_v4/analysis/mech.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looprank.pretrain.stats4 import boot_weights, ci, dump  # noqa: E402

RES = ROOT / "results" / "pilot_v4"
NPZ = ROOT / "cache" / "pilot_v4" / "mech" / "mech"
ARCHS = ("A4", "B256", "S256")
SEEDS = (3, 4, 5)
WHERE = ("b1", "b2", "both")


def lj(p):
    return json.loads(p.read_text()) if p.exists() else None


def offdiag(C):
    C = np.asarray(C)
    iu = np.triu_indices(C.shape[0], 1)
    return float(C[iu].mean())


def adjacent(C):
    C = np.asarray(C)
    return float(np.mean([C[i, i + 1] for i in range(C.shape[0] - 1)]))


def main():
    out = {"note": "Exploratory (Stage 25 diagnostics on frozen checkpoints)", "interventions": {}, "contrasts": {},
           "grads": {}, "grads_1b": {}, "repr": {}, "missing": []}
    runs = {a: {s: lj(RES / "mech" / f"{a}-s{s}_all.json") for s in SEEDS} for a in ARCHS}
    for a in ARCHS:
        for s in SEEDS:
            if runs[a][s] is None:
                out["missing"].append(f"{a}-s{s}_all")
    # ---------------------------------------------------------------- interventions: per-seed table
    for a in ARCHS:
        rs = {s: r for s, r in runs[a].items() if r is not None}
        if not rs:
            continue
        names = list(next(iter(rs.values()))["interventions"]["per_intervention"])
        tab = {}
        for n in names:
            vals = {k: [r["interventions"]["per_intervention"][n].get(k) for r in rs.values()]
                    for k in ("dnll", "kl", "top1_agree")}
            tab[n] = {"dnll_seeds": vals["dnll"], "dnll_mean": float(np.mean(vals["dnll"])),
                      "kl_mean": float(np.mean([v for v in vals["kl"] if v is not None])) if n != "I0" else 0.0,
                      "top1_mean": float(np.mean([v for v in vals["top1_agree"] if v is not None])) if n != "I0" else 1.0}
            ss = [r["interventions"]["per_intervention"][n].get("state_stats") for r in rs.values()]
            if ss and all(ss):
                b = sorted(ss[0])
                tab[n]["state_stats"] = {k: {m: float(np.mean([x[k][m] for x in ss])) for m in ss[0][k] if m != "n"} for k in b}
        out["interventions"][a] = {"seeds": sorted(rs), "I0_nll_seeds": [r["interventions"]["per_intervention"]["I0"]["nll"]
                                                                          for r in rs.values()], "table": tab}
    # ---------------------------------------------------------------- contrasts with document bootstrap
    Z = {a: {s: (np.load(NPZ / f"{a}-s{s}_interv_perdoc.npz") if (NPZ / f"{a}-s{s}_interv_perdoc.npz").exists() else None)
             for s in SEEDS} for a in ARCHS}
    W = None
    for a in ARCHS:
        zs = [z for z in Z[a].values() if z is not None]
        if len(zs) != len(SEEDS):
            continue
        nt = zs[0]["ntok_doc"].astype(np.float64)
        if W is None:
            W = boot_weights(len(nt))
            WN = W @ nt

        def eff(key, zs=zs, nt=nt):
            """seed-averaged per-document ΔNLL sums of intervention `key` vs I0 -> (point, bootstrap draws, per-seed)."""
            d = np.mean([z[key] - z["I0"] for z in zs], 0)
            return float(d.sum() / nt.sum()), (W @ d) / WN, [float((z[key] - z["I0"]).sum() / nt.sum()) for z in zs]
        C = {}
        for w in WHERE:
            g = lambda n: eff(f"{n}__{w}")       # noqa: E731
            e = {n: g(n) for n in ("I1_static_zero", "I2_dyn_zero", "I3_static_posmean", "I4_dyn_posmean", "I5_static_shuffle",
                                   "I6_dyn_shuffle", "I8_dyn_keep_prev", "I9e_static_add_equal_energy",
                                   "I10e_dyn_add_equal_energy", "I11s_static_same_token", "I11d_dyn_same_token",
                                   "I12s_static_earlier_pos", "I12d_dyn_earlier_pos", "I7_static_from_block")}
            for n, (p, bs, per) in e.items():
                C[f"{n}@{w}"] = {"dnll": p, "ci": ci(bs), "per_seed": per}
            for grp, sh, tok, early, pm, zero in (("static", "I5_static_shuffle", "I11s_static_same_token", "I12s_static_earlier_pos",
                                                   "I3_static_posmean", "I1_static_zero"),
                                                  ("dynamic", "I6_dyn_shuffle", "I11d_dyn_same_token", "I12d_dyn_earlier_pos",
                                                   "I4_dyn_posmean", "I2_dyn_zero")):
                # fraction of the cross-document-swap damage removed by a donor with the same token id / same document
                for lab, k in (("same_token_recovery", tok), ("same_doc_earlier_pos_recovery", early),
                               ("posmean_recovery", pm)):
                    p = 1 - e[k][0] / e[sh][0]
                    bs = 1 - e[k][1] / e[sh][1]
                    per = [1 - x / y for x, y in zip(e[k][2], e[sh][2])]
                    C[f"{grp}:{lab}@{w}"] = {"value": p, "ci": ci(bs), "per_seed": per}
            p = e["I9e_static_add_equal_energy"][0] - e["I10e_dyn_add_equal_energy"][0]
            bs = e["I9e_static_add_equal_energy"][1] - e["I10e_dyn_add_equal_energy"][1]
            per = [x - y for x, y in zip(e["I9e_static_add_equal_energy"][2], e["I10e_dyn_add_equal_energy"][2])]
            C[f"equal_energy_static_minus_dynamic@{w}"] = {"dnll": p, "ci": ci(bs), "per_seed": per}
        out["contrasts"][a] = C
    # ---------------------------------------------------------------- gradients
    for key, src, suffix in (("grads", "mech", "_all"), ("grads_1b", "mech_1b", "_grads")):
        for a in ARCHS:
            rs = {s: lj(RES / src / f"{a}-s{s}{suffix}.json") for s in SEEDS}
            rs = {s: r["grads"] for s, r in rs.items() if r and "grads" in r}
            if not rs:
                continue
            out[key][a] = {
                "seeds": sorted(rs),
                "offdiag_cos_seeds": [offdiag(g["cos_mean"]) for g in rs.values()],
                "adjacent_cos_seeds": [adjacent(g["cos_mean"]) for g in rs.values()],
                "cos_mean": np.mean([g["cos_mean"] for g in rs.values()], 0).tolist(),
                "call_norm_mean": np.mean([g["norm_mean"] for g in rs.values()], 0).tolist(),
                "sum_check_rel_max": float(max(max(g["sum_check_rel"]) for g in rs.values())),
                "rerun_noise_rel_max": float(max(max(g["rerun_noise_rel"]) for g in rs.values())),
                "emb_grad_norm_seeds": [g["emb_grad_norm_mean"] for g in rs.values()],
                "bound_grad": {b: {k: float(np.mean([g["bound_grad"][b][k] for g in rs.values()]))
                                   for k in next(iter(rs.values()))["bound_grad"][b]} for b in next(iter(rs.values()))["bound_grad"]},
                "batches": f'{next(iter(rs.values()))["n_batches"]} x {next(iter(rs.values()))["batch"]}',
            }
        if "A4" in out[key]:
            for a in ("B256", "S256"):
                if a in out[key]:
                    d = [x - y for x, y in zip(out[key][a]["offdiag_cos_seeds"], out[key]["A4"]["offdiag_cos_seeds"])]
                    out[key][a]["offdiag_minus_A4_per_seed"] = d
    # ---------------------------------------------------------------- representation
    for a in ARCHS:
        rs = [r["repr"] for r in runs[a].values() if r and "repr" in r]
        if not rs:
            continue
        keys = [k for k, v in rs[0].items() if isinstance(v, (int, float))]
        out["repr"][a] = {k: {"mean": float(np.mean([r[k] for r in rs])), "seeds": [r[k] for r in rs]} for k in keys}
        for k in ("read_weight_energy_per_dim", "write_weight_energy_per_dim"):
            if k in rs[0]:
                out["repr"][a][k] = {g: float(np.mean([r[k][g] for r in rs])) for g in rs[0][k]}
        out["repr"][a]["groups"] = rs[0].get("groups")
    dump(out, RES / "analysis" / "mech.json")
    # ---------------------------------------------------------------- printout
    print("missing:", out["missing"])
    for a, C in out["contrasts"].items():
        print(f"== {a}")
        for k, v in C.items():
            if k.endswith("@both"):
                val = v.get("dnll", v.get("value"))
                print(f"  {k:52s} {val:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] seeds {['%+.4f' % x for x in v['per_seed']]}")
    for key in ("grads", "grads_1b"):
        for a, g in out[key].items():
            print(key, a, "offdiag", [round(x, 4) for x in g["offdiag_cos_seeds"]], "adjacent",
                  [round(x, 4) for x in g["adjacent_cos_seeds"]], "norms", [round(x, 3) for x in g["call_norm_mean"]],
                  "sumcheck", round(g["sum_check_rel_max"], 4), "rerun", round(g["rerun_noise_rel_max"], 4))
    for a, r in out["repr"].items():
        print("repr", a, {k: round(v["mean"], 3) for k, v in r.items() if isinstance(v, dict) and "mean" in v and
                          (k.startswith(("cos_h1_h4", "cka_h1_h4", "relupd", "lens_nll")))})


if __name__ == "__main__":
    main()
