"""Stage 1 (GPU): streaming second moments of recurrent states / updates, per-token statistics and
per-sequence (local) SVD statistics. No full activations are stored.

  scripts/slurm/submit.sh --name stage1 --time 00:40:00 -- scripts/stage1_moments.py
Outputs: cache/pilot_v1/moments/<set>.pt (Moments states, float64), results/pilot_v1/stage1/{token_stats.json,
local_svd.parquet}, cache/pilot_v1/stage1/token_arrays_<set>.npz.
"""
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank import linalg as LA  # noqa: E402
from looprank.common import CACHE, DATA, RES, job_info, write_json  # noqa: E402
from looprank.data import SeqSet, batches  # noqa: E402
from looprank.loops import OuroLoop, natural_trajectory  # noqa: E402
from looprank.model_io import load_model, param_fingerprint  # noqa: E402

SETS = ["wt_calib", "wt_dev", "c4_calib", "c4_dev"]
OBJ = (["h0", "h1", "h2", "h3", "h4", "d0", "d1", "d2", "d3", "c2", "c3", "c4", "u1", "u2", "u3", "e2", "e3"])
LOCAL_OBJ = ["d0", "d1", "d2", "d3", "h1", "c3"]
RANKS = (8, 16, 32, 64, 128, 256)


def objects(traj):
    h = [t.float() for t in traj]
    o = {f"h{t}": h[t] for t in range(5)}
    for t in range(4):
        o[f"d{t}"] = h[t + 1] - h[t]
    for t in (2, 3, 4):
        o[f"c{t}"] = h[t] - h[1]
    for t in (1, 2, 3):
        d = o[f"d{t}"]
        o[f"u{t}"] = d / (d.norm(dim=-1, keepdim=True) + 1e-12)
    for t in (2, 3):
        o[f"e{t}"] = h[t] - h[0]       # displacement from the token embedding (embedding-anchor basis)
    return o


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B")
    ap.add_argument("--prefix", default="", help="e.g. ouro26_ (Stage 6): prefixes cache files, results go to stage6/")
    ap.add_argument("--sets", default=",".join(SETS))
    args = ap.parse_args()
    P = args.prefix
    t0 = time.time()
    (CACHE / "moments").mkdir(parents=True, exist_ok=True)
    (CACHE / "stage1").mkdir(parents=True, exist_ok=True)
    out = RES / "stage1" if not P else RES / "stage6" / P.rstrip("_")
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.model)
    fp0 = param_fingerprint(model)
    lm = OuroLoop(model)
    d = lm.d
    tok_summary = {}
    for name in args.sets.split(","):
        ss = SeqSet.load(DATA / f"{name}.npz")
        M = {k: LA.Moments(d, device="cuda") for k in OBJ}
        arrs = defaultdict(list)
        with torch.no_grad():
            for idx, ids, am in batches(ss, 32):
                ctx = lm.prepare(ids, am)
                real = ctx["attention_mask"].bool()
                traj = natural_trajectory(lm, ctx)
                o = objects(traj)
                for k in OBJ:
                    M[k].update(o[k][real])
                # per-token statistics
                for t in range(5):
                    arrs[f"norm_h{t}"].append(o[f"h{t}"][real].norm(dim=-1).cpu())
                for t in range(4):
                    dn = o[f"d{t}"][real].norm(dim=-1)
                    arrs[f"norm_d{t}"].append(dn.cpu())
                    arrs[f"rel_d{t}"].append((dn / (o[f"h{t}"][real].norm(dim=-1) + 1e-12)).cpu())
                for t in (1, 2):
                    a, b = o[f"d{t}"][real], o[f"d{t + 1}"][real]
                    arrs[f"cos_d{t}_d{t + 1}"].append(torch.nn.functional.cosine_similarity(a, b, dim=-1).cpu())
                a, b = o["d1"][real], o["d3"][real]
                arrs["cos_d1_d3"].append(torch.nn.functional.cosine_similarity(a, b, dim=-1).cpu())
                arrs["cos_d0_d1"].append(torch.nn.functional.cosine_similarity(o["d0"][real], o["d1"][real], dim=-1).cpu())
                del traj, o
        torch.save({k: m.state() for k, m in M.items()}, CACHE / "moments" / f"{P}{name}.pt")
        arrs = {k: torch.cat(v).numpy() for k, v in arrs.items()}
        np.savez_compressed(CACHE / "stage1" / f"token_arrays_{P}{name}.npz", **arrs)
        tok_summary[name] = {k: {"mean": float(v.mean()), "median": float(np.median(v)), "q05": float(np.quantile(v, 0.05)),
                                 "q95": float(np.quantile(v, 0.95)), "n": int(v.size)} for k, v in arrs.items()}
        print(name, "moments done", f"{time.time() - t0:.1f}s", flush=True)

    # ---------------- local (per-sequence) SVD on the calibration set + energy captured by global bases
    Mc = torch.load(CACHE / "moments" / f"{P}wt_calib.pt", weights_only=False)
    glob = {}
    for k in LOCAL_OBJ:
        mm = LA.Moments.from_state(Mc[k])
        w, V = LA.eig_desc(mm.second_moment())
        glob[k] = V[:, :max(RANKS)].float().cuda()
    rows = []
    ss = SeqSet.load(DATA / "wt_dev.npz")      # held-out sequences: local structure vs the global calibration basis
    with torch.no_grad():
        for idx, ids, am in batches(ss, 16):
            ctx = lm.prepare(ids, am)
            traj = natural_trajectory(lm, ctx)
            o = objects(traj)
            for i in range(len(idx)):
                n = int(am[i].sum())
                for k in LOCAL_OBJ:
                    X = o[k][i, :n]
                    st, lam = LA.local_svd_stats(X, RANKS)
                    tot = float(X.double().square().sum())
                    for r in RANKS:
                        st[f"global_energy_r{r}"] = float((X @ glob[k][:, :r]).double().square().sum() / tot)
                    rows.append({"doc": ss.doc[idx[i]], "obj": k, "n_tok": n, **st})
            del traj, o
    pd.DataFrame(rows).to_parquet(out / "local_svd_wt_dev.parquet")
    fp1 = param_fingerprint(model)
    write_json(out / "token_stats.json", {"model": args.model, "token_stats": tok_summary, "frozen_backbone_ok": fp0 == fp1,
                                          "param_fingerprint": fp0, "elapsed_s": time.time() - t0})
    job_info({"script": "stage1_moments"})
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
