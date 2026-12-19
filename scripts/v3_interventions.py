"""Pilot v3 Stage 19: dynamic-state interventions and latent structure (PILOT_V3_PLAN.md §11).

    scripts/v3_interventions.py --ckpts a.pt,b.pt --set confirm3 --stage confirm [--cross cross3]

For every model (B/C/D family) and every intervention S0–S10 applied at boundary 1 (z into loop 3), boundary 2
(z into loop 4) or both, computes per-document NLL sums, KL(orig || int), top-1 agreement, injected-state norm and
cosine to the original state. Statistics for replacement states (means, donor banks) come from stat3 only.
Per-document arrays go to cache/pilot_v3/interv/ (not committed); aggregates with paired document bootstrap CIs to
results/pilot_v3/<stage>/interventions/<model>__<set>.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from looprank.pretrain.data import EvalSet  # noqa: E402
from looprank.pretrain.model import ArchConfig, LMConfig, LoopLM  # noqa: E402
from looprank.pretrain.train import RES3  # noqa: E402
from looprank.stats import boot_weights, ci  # noqa: E402

dev = "cuda"
CACHE = ROOT / "cache" / "pilot_v3" / "interv"
INTERV = ["S1_zero", "S2_global_mean", "S3_pos_mean", "S4_loop_mean", "S5_shuffle", "S6_earlier_pos", "S7_prev_loop",
          "S8_norm_random", "S9_same_token", "S10_static_only"]
TARGETS = {"b1": (1,), "b2": (2,), "both": (1, 2)}
BANK_WIN = 256
DONORS = 8


def load(ckpt):
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = sd["cfg"]
    m = LoopLM(LMConfig(**cfg["lm"]), ArchConfig(**cfg["arch"]), seed=cfg["seed"]).to(dev)
    m.load_state_dict(sd["model"])
    m.eval()
    m.stack_fn = torch.compile(m.stack, dynamic=False)
    return m, cfg


@torch.no_grad()
def collect_stats(m: LoopLM, es: EvalSet, bs=64):
    """stat3 statistics: global / loop / position means, same-token donor bank, position-aligned window bank."""
    r = m.arch.r
    S = {t: torch.zeros(r, dtype=torch.float64, device=dev) for t in (1, 2)}
    Sp = {t: torch.zeros(512, r, dtype=torch.float64, device=dev) for t in (1, 2)}
    Np = torch.zeros(512, dtype=torch.float64, device=dev)
    n = 0
    tok_bank = {t: torch.zeros(m.cfg.vocab, DONORS, r, device=dev) for t in (1, 2)}
    tok_cnt = torch.zeros(m.cfg.vocab, dtype=torch.long, device=dev)
    win_bank = {1: [], 2: []}
    g = torch.Generator(device="cpu").manual_seed(11)
    zs_all = {1: [], 2: []}
    for s, k, x, y in es.batches(bs):
        x, y = x.to(dev), y.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, tr = m(x, trace=True)
        valid = (y[:k] >= 0)
        for t in (1, 2):
            z = tr[f"z{t}"][:k].float()
            S[t] += z[valid].double().sum(0)
            Sp[t] += (z * valid[..., None]).double().sum(0)
            if len(zs_all[t]) < 64:
                zs_all[t].append(z[valid][::7].cpu())
        Np += valid.double().sum(0)
        n += int(valid.sum())
        full = valid.all(1)
        for t in (1, 2):
            if sum(len(b) for b in win_bank[t]) < BANK_WIN:
                win_bank[t].append(tr[f"z{t}"][:k][full].float())
        # same-token donors (reservoir-free: first DONORS occurrences per token, spread by a random subsample)
        xv, z1, z2 = x[:k][valid], tr["z1"][:k][valid].float(), tr["z2"][:k][valid].float()
        keep = torch.rand(len(xv), generator=g).to(dev) < 0.25
        xv, z1, z2 = xv[keep], z1[keep], z2[keep]
        order = torch.argsort(xv, stable=True)
        xv, z1, z2 = xv[order], z1[order], z2[order]
        uniq, counts = torch.unique_consecutive(xv, return_counts=True)
        starts = torch.cumsum(counts, 0) - counts
        rank = torch.arange(len(xv), device=dev) - torch.repeat_interleave(starts, counts)
        slot = tok_cnt[xv] + rank
        ok = slot < DONORS
        tok_bank[1][xv[ok], slot[ok]] = z1[ok]
        tok_bank[2][xv[ok], slot[ok]] = z2[ok]
        tok_cnt.index_add_(0, uniq, torch.minimum(counts, torch.full_like(counts, DONORS)))
        tok_cnt.clamp_(max=DONORS)
    glob = ((S[1] + S[2]) / (2 * n)).float()
    loop = {t: (S[t] / n).float() for t in (1, 2)}
    pos = {t: (Sp[t] / Np.clamp_min(1)[:, None]).float() for t in (1, 2)}
    wb = {t: torch.cat(win_bank[t])[:BANK_WIN] for t in (1, 2)}
    return {"glob": glob, "loop": loop, "pos": pos, "tok_bank": tok_bank, "tok_cnt": tok_cnt, "win_bank": wb,
            "z_sample": {t: torch.cat(zs_all[t]) for t in (1, 2)}}


def make_hook(kind, targets, stats, x, state, gen):
    """Returns z_hook(t, z, info). `state` keeps the (possibly intervened) previous z for S7."""

    def hook(t, z, info):
        out = z
        if t in targets:
            B, n, r = z.shape
            if kind in ("S1_zero", "S10_static_only"):
                out = torch.zeros_like(z)
            elif kind == "S2_global_mean":
                out = stats["glob"].expand_as(z).clone()
            elif kind == "S3_pos_mean":
                out = stats["pos"][t][:n].unsqueeze(0).expand_as(z).clone()
            elif kind == "S4_loop_mean":
                out = stats["loop"][t].expand_as(z).clone()
            elif kind == "S5_shuffle":
                wb = stats["win_bank"][t]
                idx = torch.randint(0, len(wb), (B,), generator=gen).to(dev)
                out = wb[idx][:, :n].clone()
            elif kind == "S6_earlier_pos":
                p = torch.arange(n, device=dev)
                k = (torch.rand(B, n, generator=gen).to(dev) * p.clamp_min(1)).floor().long() + 1
                src = (p.unsqueeze(0) - k).clamp_min(0)
                src[:, 0] = 0
                out = torch.gather(z, 1, src.unsqueeze(-1).expand(B, n, r)).clone()
            elif kind == "S7_prev_loop":
                out = torch.zeros_like(z) if t == 1 else state["prev"].clone()
            elif kind == "S8_norm_random":
                v = torch.randn(z.shape, generator=gen).to(dev)
                out = v / v.norm(dim=-1, keepdim=True) * z.norm(dim=-1, keepdim=True)
            elif kind == "S9_same_token":
                cnt = stats["tok_cnt"][x]
                slot = (torch.rand(B, n, generator=gen).to(dev) * cnt.clamp_min(1)).floor().long()
                don = stats["tok_bank"][t][x, slot]
                out = torch.where((cnt > 0).unsqueeze(-1), don, stats["loop"][t].expand_as(z))
            state.setdefault("inj", []).append((t, out.norm(dim=-1), Fn.cosine_similarity(out, z, dim=-1, eps=1e-8)))
        state["prev"] = z          # S7: the next boundary receives the ORIGINAL previous state (z3 <- z2), not the replaced one
        return out
    return hook


@torch.no_grad()
def run_set(m: LoopLM, es: EvalSet, stats, bs=64, seed=0):
    """Outer loop over batches, inner loop over interventions: the unintervened log-probs are kept for ONE batch only.
    Every intervention has its own generator (seed + index), so random draws do not depend on the loop order."""
    nd = es.n_docs
    configs = [("S0_orig", None)] + [(k, tg) for k in INTERV for tg in TARGETS if not (k == "S10_static_only" and tg != "both")]
    keys = [name if tg is None else f"{name}|{tg}" for name, tg in configs]
    gens = {key: torch.Generator(device="cpu").manual_seed(seed * 1000 + i) for i, key in enumerate(keys)}
    acc = {key: {"nll": np.zeros(nd), "kl": np.zeros(nd), "agree": np.zeros(nd), "norms": [], "coss": []} for key in keys}
    for s, k, x, y in es.batches(bs):
        x, y = x.to(dev), y.to(dev)
        valid = (y >= 0)
        d = es.doc_of[s:s + k]
        lpo = pred_o = None
        for (name, tg), key in zip(configs, keys):
            state = {}
            hook = None if tg is None else make_hook(name, TARGETS[tg], stats, x, state, gens[key])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = m(x, z_hook=hook)
            lp = torch.log_softmax(lg.float(), -1)
            tok_nll = -lp.gather(-1, y.clamp_min(0).unsqueeze(-1)).squeeze(-1) * valid
            pred = lp.argmax(-1)
            if tg is None:
                lpo, pred_o = lp, pred
                kl_t = torch.zeros_like(tok_nll)
                ag = valid.float()
            else:
                kl_t = (lpo.exp() * (lpo - lp)).sum(-1) * valid
                ag = (pred == pred_o).float() * valid
            a = acc[key]
            np.add.at(a["nll"], d, tok_nll[:k].sum(1).double().cpu().numpy())
            np.add.at(a["kl"], d, kl_t[:k].sum(1).double().cpu().numpy())
            np.add.at(a["agree"], d, ag[:k].sum(1).double().cpu().numpy())
            for (t, nrm, cs) in state.get("inj", []):
                vv = valid[:k]
                a["norms"].append(float(nrm[:k][vv].mean()))
                a["coss"].append(float(cs[:k][vv].mean()))
            del lg, lp
    return {key: {"nll_doc": a["nll"], "kl_doc": a["kl"], "agree_doc": a["agree"],
                  "inj_norm": float(np.mean(a["norms"])) if a["norms"] else None,
                  "inj_cos": float(np.mean(a["coss"])) if a["coss"] else None} for key, a in acc.items()}


@torch.no_grad()
def structure(m: LoopLM, es: EvalSet, bs=64, max_batches=40):
    """Latent covariance spectra, dead dims, gate statistics, gate-surprisal correlation, per-loop readouts."""
    r = m.arch.r
    zs = {1: [], 2: []}
    gs = {1: [], 2: []}
    surpr = []
    readout = {}
    for bi, (s, k, x, y) in enumerate(es.batches(bs)):
        if bi >= max_batches:
            break
        x, y = x.to(dev), y.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, tr = m(x, trace=True)
        valid = (y[:k] >= 0)
        lp = torch.log_softmax(lg[:k].float(), -1)
        surpr.append((-lp.gather(-1, y[:k].clamp_min(0).unsqueeze(-1)).squeeze(-1))[valid].cpu())
        for t in (1, 2):
            zs[t].append(tr[f"z{t}"][:k][valid].float().cpu())
            if f"g{t}" in tr:
                gs[t].append(tr[f"g{t}"][:k][valid].float().cpu())
        for hk in [k_ for k_ in tr if k_.startswith("h")]:
            lgh = (tr[hk][:k].float() @ m.emb.weight.float().t())
            nl = Fn.cross_entropy(lgh[valid], y[:k][valid], reduction="sum")
            readout.setdefault(hk, [0.0, 0])
            readout[hk][0] += float(nl)
            readout[hk][1] += int(valid.sum())
    out = {"readout_nll": {k: v[0] / v[1] for k, v in readout.items()}}
    surpr = torch.cat(surpr)
    for t in (1, 2):
        Z = torch.cat(zs[t]).double()
        C = torch.cov(Z.t())
        ev = torch.linalg.eigvalsh(C).flip(0).clamp_min(0)
        p = ev / ev.sum()
        var = Z.var(0)
        out[f"z{t}"] = {"eig": ev.tolist(), "eff_rank_entropy": float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum())),
                        "stable_rank": float(ev.sum() / ev[0]), "channel_var_min": float(var.min()),
                        "channel_var_mean": float(var.mean()), "dead_dims": int((var < 1e-3 * var.mean()).sum()),
                        "mean_norm": float(Z.norm(dim=1).mean()), "mean_vec_norm": float(Z.mean(0).norm())}
        if gs[t]:
            G = torch.cat(gs[t])
            ent = -(G * G.clamp_min(1e-12).log() + (1 - G) * (1 - G).clamp_min(1e-12).log())
            gm = G.mean(1)
            rk = lambda v: torch.argsort(torch.argsort(v)).double()  # noqa: E731
            sp = float(np.corrcoef(rk(gm).numpy(), rk(surpr).numpy())[0, 1]) if m.arch.gate != "scale" else \
                float(np.corrcoef(rk(gm).numpy(), rk(surpr).numpy())[0, 1])
            out[f"g{t}"] = {"mean": float(G.mean()), "std": float(G.std()), "token_std_of_mean": float(gm.std()),
                            "sat_lt05_gt95": float(((G < 0.05) | (G > 0.95)).float().mean()),
                            "entropy_nats": float(ent.mean()), "spearman_gate_mean_vs_surprisal": sp,
                            "hist": np.histogram(G.numpy().ravel(), bins=20, range=(0, 2 if m.arch.gate == "scale" else 1))[0].tolist()}
    # subspace overlap between loops (top-k principal directions, k = r/4)
    kk = max(1, r // 4)

    def top(Z):
        C = torch.cov(Z.double().t())
        _, V = torch.linalg.eigh(C)
        return V[:, -kk:]
    V1, V2 = top(torch.cat(zs[1])), top(torch.cat(zs[2]))
    out["loop_subspace_overlap_k"] = kk
    out["loop_subspace_overlap"] = float((V1.t() @ V2).pow(2).sum() / kk)
    out["_top"] = {1: V1, 2: V2}
    return out


def summarize(res, ntok, W):
    nt = W @ ntok
    base = res["S0_orig"]["nll_doc"]
    out = {"S0_orig": {"nll": float(base.sum() / ntok.sum())}}
    zero_both = res["S1_zero|both"]["nll_doc"]
    for key, v in res.items():
        if key == "S0_orig":
            continue
        d = v["nll_doc"] - base
        bs = (W @ d) / nt
        rec = {"nll": float(v["nll_doc"].sum() / ntok.sum()), "dnll": float(d.sum() / ntok.sum()),
               "dnll_ci": ci(bs), "kl": float(v["kl_doc"].sum() / ntok.sum()),
               "top1_agree": float(v["agree_doc"].sum() / ntok.sum()), "inj_norm": v["inj_norm"], "inj_cos": v["inj_cos"]}
        out[key] = rec
    # derived: D_state, R_shuffle, recovery of mean-type replacements (both boundaries)
    D = (zero_both - base)
    Db = (W @ D) / nt
    out["D_state"] = {"value": float(D.sum() / ntok.sum()), "ci": ci(Db)}
    for key in ("S5_shuffle|both", "S2_global_mean|both", "S3_pos_mean|both", "S4_loop_mean|both", "S9_same_token|both",
                "S6_earlier_pos|both", "S8_norm_random|both"):
        X = res[key]["nll_doc"]
        num = (X - base)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio_bs = ((W @ num) / nt) / Db
            rec_bs = ((W @ (zero_both - X)) / nt) / Db
        nm = key.split("|")[0]
        out[f"R_{nm}"] = {"value": float(num.sum() / D.sum()), "ci": ci(ratio_bs)}
        out[f"Rec_{nm}"] = {"value": float((zero_both - X).sum() / D.sum()), "ci": ci(rec_bs)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--set", default="dev3")
    ap.add_argument("--cross", default="")
    ap.add_argument("--stage", default="screen")
    args = ap.parse_args()
    od = RES3 / args.stage / "interventions"
    od.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    es = EvalSet(args.set)
    stat = EvalSet("stat3")
    xs = EvalSet(args.cross) if args.cross else None
    W = boot_weights(es.n_docs)
    for ck in args.ckpts.split(","):
        t0 = time.time()
        m, cfg = load(ck)
        assert m.arch.kind != "A" and m.arch.r > 0
        stats = collect_stats(m, stat)
        res = run_set(m, es, stats)
        summ = summarize(res, es.ntok_doc, W)
        st = structure(m, es)
        tops = st.pop("_top")
        if xs is not None:
            stx = structure(m, xs)
            topx = stx.pop("_top")
            kk = st["loop_subspace_overlap_k"]
            st["corpus_subspace_overlap"] = {f"z{t}": float((tops[t].t() @ topx[t]).pow(2).sum() / kk) for t in (1, 2)}
            st["cross_set"] = {k: v for k, v in stx.items() if k in ("readout_nll", "z1", "z2", "g1", "g2")}
        rec = {"ckpt": ck, "name": cfg["name"], "set": args.set, "n_docs": es.n_docs, "summary": summ, "structure": st,
               "elapsed_s": time.time() - t0}
        (od / f"{cfg['name']}__{args.set}.json").write_text(json.dumps(rec, indent=1))
        np.savez(CACHE / f"{args.stage}__{cfg['name']}__{args.set}.npz",
                 **{k.replace("|", "__"): v["nll_doc"] for k, v in res.items()}, ntok=es.ntok_doc)
        print(cfg["name"], json.dumps({k: (v["dnll"] if "dnll" in v else v) for k, v in summ.items()
                                       if k.endswith("|both") or k.startswith(("D_state", "R_S5", "Rec_S3", "Rec_S4"))}), flush=True)
        print(f"  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
