"""Stage 1 analysis (CPU): spectra, effective ranks, held-out / cross-corpus / cross-loop energy, subspace overlaps,
local (per-sequence) vs global low rank. Reads cache/pilot_v1/moments/*.pt and results/pilot_v1/stage1/*.

  scripts/slurm/submit.sh --cpu --name an-stage1 --time 00:20:00 -- scripts/analyze_stage1.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank import linalg as LA  # noqa: E402
from looprank.bases import POOLS  # noqa: E402
from looprank.common import CACHE, RES, write_json  # noqa: E402

OUT = RES / "stage1"
RGRID = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
OBJS = ["h0", "h1", "h2", "h3", "h4", "d0", "d1", "d2", "d3", "c2", "c3", "c4", "u1", "u2", "u3", "e2", "e3",
        "dpool123", "dpool12", "cpool23", "cpool234", "hpool23"]


def load(name):
    st = torch.load(CACHE / "moments" / f"{name}.pt", weights_only=False)
    out = {}
    for k in OBJS:
        if k in POOLS:
            m = LA.Moments.from_state(st[POOLS[k][0]])
            for kk in POOLS[k][1:]:
                m.merge(LA.Moments.from_state(st[kk]))
        else:
            m = LA.Moments.from_state(st[k])
        out[k] = m
    return out


def main():
    torch.set_num_threads(16)
    sets = {n: load(n) for n in ("wt_calib", "wt_dev", "c4_calib", "c4_dev")}
    eig = {}
    rows = []
    for sname in ("wt_calib", "c4_calib"):
        for k in OBJS:
            m = sets[sname][k]
            for cen in (False, True):
                w, V = LA.eig_desc(m.cov() if cen else m.second_moment())
                eig[(sname, k, cen)] = (w.numpy(), V)
                st = LA.spectrum_stats(w.numpy())
                sm = m.second_moment()
                mean_frac = float(m.mean.dot(m.mean) / torch.trace(sm))
                rows.append({"set": sname, "obj": k, "centered": cen, "n": m.n, "mean_energy_frac": mean_frac, **st})
    spec = pd.DataFrame(rows)
    spec.to_csv(OUT / "spectrum_summary.csv", index=False)
    np.savez_compressed(OUT / "eigenvalues.npz", **{f"{s}|{k}|{'c' if c else 'u'}": v[0] for (s, k, c), v in eig.items()})

    # held-out / cross-corpus energy curves (bases from *_calib, energy on any set)
    erows = []
    for basis_set in ("wt_calib", "c4_calib"):
        for k in OBJS:
            for cen in (False, True):
                V = eig[(basis_set, k, cen)][1]
                for eval_set in ("wt_calib", "wt_dev", "c4_calib", "c4_dev"):
                    m = sets[eval_set][k]
                    S = m.cov() if cen else m.second_moment()
                    tr = float(torch.trace(S))
                    proj = (V.T @ S @ V).diagonal()
                    cum = torch.cumsum(proj, 0) / tr
                    for r in RGRID:
                        erows.append({"basis_set": basis_set, "eval_set": eval_set, "obj": k, "centered": cen, "r": r,
                                      "energy": float(cum[r - 1])})
    ecur = pd.DataFrame(erows)
    ecur.to_csv(OUT / "energy_curves.csv", index=False)

    # cross-loop transfer: basis of object a (wt_calib) on object b (wt_dev), relative to b's own basis
    trows = []
    fam = {"updates": ["d1", "d2", "d3", "dpool123"], "states": ["h1", "h2", "h3", "h4"], "cumulative": ["c2", "c3", "c4", "cpool23"]}
    for fname, objs in fam.items():
        for a in objs:
            Va = eig[("wt_calib", a, False)][1]
            for b in objs:
                if b in POOLS:
                    continue
                S = sets["wt_dev"][b].second_moment()
                tr = float(torch.trace(S))
                Vb = eig[("wt_calib", b, False)][1]
                for r in (16, 32, 64, 128, 256, 512):
                    ea = float(torch.trace(Va[:, :r].T @ S @ Va[:, :r]) / tr)
                    eb = float(torch.trace(Vb[:, :r].T @ S @ Vb[:, :r]) / tr)
                    trows.append({"family": fname, "basis_obj": a, "eval_obj": b, "r": r, "energy": ea, "own_energy": eb,
                                  "transfer_ratio": ea / eb, "overlap": LA.subspace_overlap(Va[:, :r], Vb[:, :r])})
    pd.DataFrame(trows).to_csv(OUT / "cross_loop_transfer.csv", index=False)

    # subspace overlaps / principal angles between notable pairs
    orows = []
    pairs = [("d1", "d2"), ("d2", "d3"), ("d1", "d3"), ("d1", "h2"), ("d2", "h3"), ("cpool23", "dpool12"),
             ("cpool23", "hpool23"), ("d0", "d1"), ("c2", "c3")]
    for a, b in pairs:
        for r in (8, 32, 64, 128, 256):
            Va, Vb = eig[("wt_calib", a, False)][1][:, :r], eig[("wt_calib", b, False)][1][:, :r]
            ang = np.degrees(LA.principal_angles(Va, Vb))
            orows.append({"a": a, "b": b, "r": r, "overlap": LA.subspace_overlap(Va, Vb), "random_expect": r / 2048,
                          "angle_min_deg": float(ang.min()), "angle_median_deg": float(np.median(ang)),
                          "angle_max_deg": float(ang.max())})
    for k in ("d1", "d2", "d3", "dpool123", "cpool23", "hpool23"):   # cross-corpus basis agreement
        for r in (8, 32, 64, 128, 256):
            Va, Vb = eig[("wt_calib", k, False)][1][:, :r], eig[("c4_calib", k, False)][1][:, :r]
            ang = np.degrees(LA.principal_angles(Va, Vb))
            orows.append({"a": f"wt:{k}", "b": f"c4:{k}", "r": r, "overlap": LA.subspace_overlap(Va, Vb), "random_expect": r / 2048,
                          "angle_min_deg": float(ang.min()), "angle_median_deg": float(np.median(ang)), "angle_max_deg": float(ang.max())})
    pd.DataFrame(orows).to_csv(OUT / "subspace_overlap.csv", index=False)

    # local vs global
    loc = pd.read_parquet(OUT / "local_svd_wt_dev.parquet")
    agg = {}
    for obj, g in loc.groupby("obj"):
        a = {"n_seqs": len(g)}
        for c in ["stable_rank", "entropy_eff_rank", "rank_50", "rank_90", "rank_95", "rank_99"]:
            a[f"local_{c}_mean"] = float(g[c].mean())
            a[f"local_{c}_median"] = float(g[c].median())
        for r in (8, 16, 32, 64, 128, 256):
            a[f"local_energy_r{r}"] = float(g[f"local_energy_r{r}"].mean())
            a[f"global_energy_r{r}"] = float(g[f"global_energy_r{r}"].mean())
        agg[obj] = a
    pd.DataFrame(agg).T.to_csv(OUT / "local_vs_global.csv")

    # compact summary for the report
    def sget(obj, cen, key, s="wt_calib"):
        return float(spec[(spec.set == s) & (spec.obj == obj) & (spec.centered == cen)][key].iloc[0])

    def eget(obj, r, eval_set="wt_dev", basis_set="wt_calib", cen=False):
        q = ecur[(ecur.basis_set == basis_set) & (ecur.eval_set == eval_set) & (ecur.obj == obj) & (ecur.centered == cen) & (ecur.r == r)]
        return float(q.energy.iloc[0])

    summ = {}
    for k in OBJS:
        summ[k] = {"stable_rank_u": sget(k, False, "stable_rank"), "eff_rank_u": sget(k, False, "entropy_eff_rank"),
                   "rank90_u": sget(k, False, "rank_90"), "rank95_u": sget(k, False, "rank_95"), "rank99_u": sget(k, False, "rank_99"),
                   "stable_rank_c": sget(k, True, "stable_rank"), "eff_rank_c": sget(k, True, "entropy_eff_rank"),
                   "rank90_c": sget(k, True, "rank_90"), "rank99_c": sget(k, True, "rank_99"),
                   "mean_energy_frac": sget(k, False, "mean_energy_frac"),
                   **{f"heldout_wt_r{r}": eget(k, r) for r in (32, 64, 128, 256, 512)},
                   **{f"cross_c4_r{r}": eget(k, r, "c4_dev") for r in (64, 128, 256)},
                   **{f"c4basis_on_wt_r{r}": eget(k, r, "wt_dev", "c4_calib") for r in (64, 128, 256)}}
    write_json(OUT / "summary.json", summ)
    print(pd.DataFrame(summ).T[["eff_rank_u", "rank90_u", "rank99_u", "eff_rank_c", "rank90_c", "mean_energy_frac",
                                "heldout_wt_r128", "cross_c4_r128"]].round(3).to_string())
    print(pd.DataFrame(agg).T[["local_rank_90_mean", "local_energy_r32", "global_energy_r32", "local_energy_r128",
                               "global_energy_r128"]].round(3).to_string())


if __name__ == "__main__":
    main()
