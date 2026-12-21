"""Learned interface parameters of the v5 injection / soft-mixing models (CPU; exploratory, answers report Q7).

    scripts/v5_iface.py --models R3-s0=cache/.../final.pt,... --out iface_1b.json

Per checkpoint: R3 a, c; R7 B_j; HA/HR-lc g = sigmoid(gate_a); R5 dW_y, W_b (norms, diagonals). Every per-channel vector
is summarised by quantiles, bimodality (fraction < 0.1 / > 0.9 for gates), mean binary entropy (gates), and the means
over the S256 static (0-255) and dynamic (256-511) halves; across seeds of one family: Pearson correlation of the
vectors (is the learned channel pattern reproducible?) and the correlation with the S256 dynamic mask.
Output: results/pilot_v5/analysis/<out>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "pilot_v5" / "analysis"
KEYS = ("inj_a", "inj_c", "inj_da", "inj_alpha", "inj_B", "gate_a", "inj_dWy", "inj_Wb")
DYN = np.r_[np.zeros(256), np.ones(256)]          # S256 split='last': coordinates 256-511 update at the boundaries


def vec_stats(v, gate=False):
    v = np.asarray(v, dtype=np.float64)
    e = {"mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()), "max": float(v.max()),
         "q05_q50_q95": np.quantile(v, [.05, .5, .95]).tolist()}
    if len(v) == 512:
        e["static_half_mean"] = float(v[:256].mean())
        e["dynamic_half_mean"] = float(v[256:].mean())
        e["corr_with_S256_dynamic_mask"] = float(np.corrcoef(v, DYN)[0, 1]) if v.std() > 0 else None
    if gate:
        c = np.clip(v, 1e-12, 1 - 1e-12)
        e["frac_lt_0.1"] = float((v < 0.1).mean())
        e["frac_gt_0.9"] = float((v > 0.9).mean())
        e["entropy_bits_mean"] = float((-(c * np.log2(c) + (1 - c) * np.log2(1 - c))).mean())
        e["hist_counts_0.1"] = np.histogram(v, bins=np.linspace(0, 1, 11))[0].tolist()
    return e


def extract(ckpt):
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    m, arch = sd["model"], sd["cfg"]["arch"]
    vecs, out = {}, {"arch": arch}
    for k in KEYS:
        if k not in m:
            continue
        v = m[k].float().numpy()
        if k == "gate_a":
            g = 1.0 / (1.0 + np.exp(-v.reshape(-1)))
            vecs["g"] = g
            out["g"] = float(g[0]) if g.size == 1 else vec_stats(g, gate=True)
        elif k == "inj_B":
            for j in range(v.shape[0]):
                b = v[j].reshape(-1)
                vecs[f"B{j}"] = b
                out[f"B{j}"] = float(b[0]) if b.size == 1 else vec_stats(b)
        elif k in ("inj_dWy", "inj_Wb"):
            d = np.diag(v)
            vecs[f"{k}_diag"] = d
            out[k] = {"fro": float(np.linalg.norm(v)), "diag": vec_stats(d),
                      "offdiag_fro": float(np.linalg.norm(v - np.diag(d))),
                      "top_singular_values": np.linalg.svd(v, compute_uv=False)[:8].tolist()}
        elif v.size == 1:
            out[k] = float(v.reshape(-1)[0])
        else:
            vecs[k] = v.reshape(-1)
            out[k] = vec_stats(vecs[k])
    return out, vecs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="name=ckpt,... (name = <family>-s<seed>)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res, fam_vecs = {"note": "learned interface parameters; exploratory (no decision uses them)", "models": {},
                     "across_seeds": {}}, {}
    for spec in a.models.split(","):
        name, ckpt = spec.split("=")
        r, v = extract(ckpt)
        r["ckpt"] = ckpt
        res["models"][name] = r
        fam = name.rsplit("-s", 1)[0]
        for k, x in v.items():
            if x.size > 1:
                fam_vecs.setdefault((fam, k), {})[name] = x
        print(name, {k: (round(x["mean"], 3) if isinstance(x, dict) and "mean" in x else x) for k, x in r.items()
                     if k not in ("arch", "ckpt", "inj_dWy", "inj_Wb")}, flush=True)
    for (fam, k), d in fam_vecs.items():
        names = sorted(d)
        if len(names) < 2:
            continue
        C = np.corrcoef(np.stack([d[n] for n in names]))
        iu = np.triu_indices(len(names), 1)
        res["across_seeds"][f"{fam}|{k}"] = {"models": names, "pairwise_corr": C[iu].tolist(),
                                             "mean_pairwise_corr": float(C[iu].mean())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / a.out).write_text(json.dumps(res, indent=1))
    print("wrote", OUT / a.out)
    print(json.dumps(res["across_seeds"], indent=1))


if __name__ == "__main__":
    sys.exit(main())
