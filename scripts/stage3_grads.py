"""Stage 3 (GPU): second moments of downstream-loss gradients at every boundary and evaluation point, plus the
sampled-label Fisher, on the calibration set A (same tokens as the PCA bases: equal data budget).

  scripts/slurm/submit.sh --name stage3-grads --time 00:30:00 -- scripts/stage3_grads.py
Writes cache/pilot_v1/moments/grads_wt_calib.pt and results/pilot_v1/explore/stage3/grad_stats.json.
Keys: g_k{k}_t{tau} (raw NLL gradient), gn_k{k}_t{tau} (unit-normalised), f_k{k} / fn_k{k} (Fisher score, τ = 1).
"""
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank import linalg as LA  # noqa: E402
from looprank.common import CACHE, DATA, RES, job_info, seed_for, write_json  # noqa: E402
from looprank.data import SeqSet, batches  # noqa: E402
from looprank.functional import boundary_grad  # noqa: E402
from looprank.loops import OuroLoop, natural_trajectory  # noqa: E402
from looprank.metrics import shift_labels  # noqa: E402
from looprank.model_io import load_model, param_fingerprint  # noqa: E402

TAUS = (0.0, 0.5, 1.0)
ZERO_TOL = 1e-10


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B")
    ap.add_argument("--prefix", default="", help="e.g. ouro26_ for Stage 6")
    a = ap.parse_args()
    P = a.prefix
    t0 = time.time()
    model = load_model(a.model)
    fp0 = param_fingerprint(model)
    lm = OuroLoop(model)
    d = lm.d
    ss = SeqSet.load(DATA / "wt_calib.npz")
    keys = [f"g_k{k}_t{t}" for k in (1, 2, 3) for t in TAUS] + [f"f_k{k}" for k in (1, 2, 3)]
    M = {k: LA.Moments(d, "cuda") for k in keys}
    Mn = {k: LA.Moments(d, "cuda") for k in keys}
    norms = defaultdict(list)
    zero = defaultdict(lambda: [0, 0])
    cost = defaultdict(float)
    gen = torch.Generator(device="cuda").manual_seed(seed_for("fisher-samples") % (2**63 - 1))
    for idx, ids, am in batches(ss, 8):
        ctx = lm.prepare(ids, am)
        real = ctx["attention_mask"].bool()
        labels, valid = shift_labels(ids.to(lm.device), am.to(lm.device))
        with torch.no_grad():
            traj = natural_trajectory(lm, ctx)
            p_full = torch.softmax(lm.readout(traj[lm.T]).float(), -1)
            sampled = torch.multinomial(p_full.reshape(-1, p_full.shape[-1]), 1, generator=gen).reshape(labels.shape)
            del p_full
        for k in (1, 2, 3):
            for key, tau, mode in [(f"g_k{k}_t{t}", t, "nll") for t in TAUS] + [(f"f_k{k}", 1.0, "fisher")]:
                torch.cuda.synchronize()
                tt = time.time()
                g, _ = boundary_grad(lm, ctx, traj, k, tau, labels, valid, mode=mode, sampled=sampled)
                torch.cuda.synchronize()
                cost[key] += time.time() - tt
                G = g[real].float()
                gn = G.norm(dim=-1)
                nz = gn > ZERO_TOL
                zero[key][0] += int((~nz).sum())
                zero[key][1] += int(nz.numel())
                M[key].update(G)                      # zero rows add nothing to the uncentred second moment
                Mn[key].update(G[nz] / gn[nz].unsqueeze(-1))
                norms[key].append(gn.cpu())
                del g, G
        del traj
    st = {k: m.state() for k, m in M.items()}
    st.update({"n" + k: m.state() for k, m in Mn.items()})     # normalised: keys 'ng_k1_t0.5', 'nf_k1'
    (CACHE / "moments").mkdir(parents=True, exist_ok=True)
    torch.save(st, CACHE / "moments" / f"{P}grads_wt_calib.pt")
    out = RES / "explore" / "stage3" if not P else RES / "stage6" / P.rstrip("_")
    out.mkdir(parents=True, exist_ok=True)
    summ = {}
    for k in keys:
        v = torch.cat(norms[k]).numpy()
        w, _ = LA.eig_desc(M[k].second_moment())
        summ[k] = {"n_states": zero[k][1], "zero_grad_rate": zero[k][0] / max(zero[k][1], 1),
                   "norm_mean": float(v.mean()), "norm_median": float(np.median(v)), "norm_q05": float(np.quantile(v, 0.05)),
                   "norm_q95": float(np.quantile(v, 0.95)), "norm_max": float(v.max()),
                   "seconds_fwd_bwd_total": cost[k], "spectrum": LA.spectrum_stats(w.cpu().numpy())}
        np.save(CACHE / "moments" / f"{P}gradnorm_{k}.npy", v)
    write_json(out / "grad_stats.json", {"model": a.model, "stats": summ, "n_seqs": len(ss.lengths), "tokens": int(ss.lengths.sum()),
                                         "frozen_backbone_ok": fp0 == param_fingerprint(model), "elapsed_s": time.time() - t0})
    job_info({"script": "stage3_grads"})
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
