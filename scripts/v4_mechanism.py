"""Stage 25 mechanism diagnostics (GPU). PILOT_V4_PLAN.md §7.

    scripts/v4_mechanism.py interv --models S256-s3=<ckpt>,... --set confirm4 --stat stat4 --out confirm/mech
    scripts/v4_mechanism.py repr   --models ... --set confirm4 --out ...
    scripts/v4_mechanism.py grads  --models ... --stat stat4 --out ...

Channel groups: every model gets an orthonormal basis split into a "static" block (d − r coordinates) and a "dynamic"
block (r coordinates):
  S_r      the coordinate split of the architecture (static = coordinates kept at the restricted boundaries);
  B/Bu/D   dynamic = span(U), static = its orthogonal complement ((I − P)x and Px);
  A4       a fixed random equal-size coordinate partition (seed 1234), only as an "ordinary model" control.
Interventions act at boundary 1 (state read by loop 3), boundary 2 (read by loop 4) or both, on one group at a time,
through the model's ``bhook`` (the v4 path).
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
from looprank.pretrain.analysis4 import cos, flat, per_call_grads  # noqa: E402
from looprank.pretrain.data import EvalSet  # noqa: E402
from looprank.pretrain.model import ArchConfig, LMConfig, LoopLM  # noqa: E402
from looprank.pretrain.train import RES4  # noqa: E402

dev = "cuda"


def ac():
    return torch.autocast(dev, dtype=torch.bfloat16)


def load(ckpt, compile_=True):
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = sd["cfg"]
    m = LoopLM(LMConfig(**cfg["lm"]), ArchConfig(**cfg["arch"]), seed=cfg["seed"])
    m.load_state_dict(sd["model"])
    m = m.to(dev).eval()
    if compile_ and dev == "cuda":
        m.stack_fn = torch.compile(m.stack, dynamic=False)
    return m


class Groups:
    """Orthonormal basis [static | dynamic] of R^d for a model; coordinates c = x Bᵀ-free form via index or matmul."""

    def __init__(self, m: LoopLM, r_ctrl=256, seed=1234):
        d = m.cfg.d
        a = m.arch
        self.kind = a.kind
        if a.kind == "S":
            dyn = m.dyn_mask.cpu()
            self.r = a.r
            self.perm = torch.cat([torch.nonzero(~dyn).flatten(), torch.nonzero(dyn).flatten()])
            self.B = None
        elif m.U_raw is not None:
            U = m.U().detach().float()
            self.r = U.shape[1]
            g = torch.Generator().manual_seed(seed)
            G = torch.randn(d, d - self.r, generator=g).to(U.device)
            G = G - U @ (U.t() @ G)
            Q = torch.linalg.qr(G)[0]
            Q = Q - U @ (U.t() @ Q)
            Q = torch.linalg.qr(Q)[0]
            self.B = torch.cat([Q, U], 1)              # d x d orthonormal, static first
            self.perm = None
        else:                                           # A: random equal-size coordinate partition (control)
            self.r = r_ctrl
            g = torch.Generator().manual_seed(seed)
            p = torch.randperm(d, generator=g)
            self.perm = torch.cat([torch.sort(p[r_ctrl:])[0], torch.sort(p[:r_ctrl])[0]])
            self.B = None
        if self.perm is not None:
            self.perm = self.perm.to(dev)
            self.inv = torch.argsort(self.perm)
        self.ds = d - self.r

    def to_c(self, x):
        return x[..., self.perm] if self.perm is not None else x.float() @ self.B

    def from_c(self, c, like):
        return (c[..., self.inv] if self.perm is not None else c @ self.B.t()).to(like.dtype)

    def split(self, x):
        c = self.to_c(x)
        return c[..., :self.ds], c[..., self.ds:]


def valid_donor_rows(valid):
    """For every (row b, position p) the next VALID row at the same position (cyclic); itself if it is the only one."""
    B, n = valid.shape
    v = valid.long()
    rank = torch.cumsum(v, 0) - 1
    count = v.sum(0).clamp_min(1)
    drank = (rank + 1) % count
    rows_by_rank = torch.zeros(n, B, dtype=torch.long, device=valid.device)
    bb = torch.arange(B, device=valid.device)[:, None].expand(B, n)
    pp = torch.arange(n, device=valid.device)[None, :].expand(B, n)
    rows_by_rank[pp[valid], rank[valid]] = bb[valid]
    donor = rows_by_rank[pp, drank.clamp_min(0)]
    return torch.where(valid, donor, bb)


@torch.no_grad()
def collect_stats(m, grp, es, bs=64, max_windows=4000, seed=0):
    """Position-conditional means of both groups at both boundaries, and a same-token donor bank (one random stat-set
    occurrence per input token id, per boundary)."""
    n, d = 512, m.cfg.d
    sums = {t: torch.zeros(n, d, device=dev, dtype=torch.float64) for t in (1, 2)}
    cnt = torch.zeros(n, device=dev, dtype=torch.float64)
    bank = {t: torch.zeros(m.cfg.vocab, d, device=dev) for t in (1, 2)}
    filled = {t: torch.zeros(m.cfg.vocab, dtype=torch.bool, device=dev) for t in (1, 2)}
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(es))[:max_windows]
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        x, y = es.X[idx].to(dev), es.Y[idx].to(dev)
        valid = y >= 0
        cap = {}

        def hook(t, st, info):
            cap[t] = st.float()
            return st
        with ac():
            m(x, bhook=hook)
        cnt += valid.sum(0).double()
        for t in (1, 2):
            c = grp.to_c(cap[t])
            sums[t] += (c * valid[..., None]).sum(0).double()
            ids = x[valid]
            cs = c[valid]
            perm = torch.from_numpy(rng.permutation(len(ids))).to(dev)
            ids, cs = ids[perm], cs[perm]
            u, first = np.unique(ids.cpu().numpy(), return_index=True)
            u = torch.from_numpy(u).to(dev)
            first = torch.from_numpy(first).to(dev)
            new = ~filled[t][u]
            bank[t][u[new]] = cs[first[new]]
            filled[t][u[new]] = True
    means = {t: (sums[t] / cnt.clamp_min(1)[:, None]).float() for t in (1, 2)}
    return {"posmean": means, "bank": bank, "filled": filled, "n_windows": int(len(order))}


# I12 donor position for every position p >= 1: a fixed uniformly drawn earlier position p - k, k in [1, p]
EARLIER = torch.from_numpy(np.array([0] + [p - np.random.default_rng(1000 + p).integers(1, p + 1) for p in range(1, 512)]))

INTERV = ["I1_static_zero", "I2_dyn_zero", "I3_static_posmean", "I4_dyn_posmean", "I5_static_shuffle", "I6_dyn_shuffle",
          "I7_static_from_block", "I8_dyn_keep_prev", "I8b_dyn_reset_h1", "I9_static_randnorm", "I10_dyn_randnorm",
          "I9e_static_add_equal_energy", "I10e_dyn_add_equal_energy", "I11s_static_same_token", "I11d_dyn_same_token",
          "I12s_static_earlier_pos", "I12d_dyn_earlier_pos"]


def make_hook(name, where, grp, stats, x_ids, valid, gen, rec):
    """Return a bhook applying intervention ``name`` at boundaries ``where`` (set of 1/2)."""
    ds = grp.ds
    Bn, n = x_ids.shape
    donor_rows = valid_donor_rows(valid)
    pos = torch.arange(n, device=dev)
    earlier = EARLIER[:n].to(dev)

    def hook(t, st, info):
        if t not in where:
            return st
        c = grp.to_c(st.float())
        cs, cd = c[..., :ds], c[..., ds:]
        grp_static = name.split("_")[1] in ("static",) or name.startswith(("I11s", "I12s"))
        tgt = cs if grp_static else cd
        if name in ("I1_static_zero", "I2_dyn_zero"):
            new = torch.zeros_like(tgt)
        elif name in ("I3_static_posmean", "I4_dyn_posmean"):
            pm = stats["posmean"][t][:n]
            new = (pm[:, :ds] if grp_static else pm[:, ds:]).expand_as(tgt)
        elif name in ("I5_static_shuffle", "I6_dyn_shuffle"):
            new = tgt[donor_rows, pos[None, :].expand(Bn, n)]
        elif name == "I7_static_from_block":
            new = grp.to_c(info["y"].float())[..., :ds]
        elif name == "I8_dyn_keep_prev":
            new = grp.to_c(info["x_prev"].float())[..., ds:]
        elif name == "I8b_dyn_reset_h1":
            new = grp.to_c(info["b"].float())[..., ds:]
        elif name in ("I9_static_randnorm", "I10_dyn_randnorm"):
            g = torch.randn(tgt.shape, generator=gen, device=dev)
            new = g / g.norm(dim=-1, keepdim=True) * tgt.norm(dim=-1, keepdim=True)
        elif name in ("I9e_static_add_equal_energy", "I10e_dyn_add_equal_energy"):
            g = torch.randn(tgt.shape, generator=gen, device=dev)
            new = tgt + g / g.norm(dim=-1, keepdim=True) * 0.25 * c.norm(dim=-1, keepdim=True)
        elif name in ("I11s_static_same_token", "I11d_dyn_same_token"):
            bk = stats["bank"][t][x_ids]
            ok = stats["filled"][t][x_ids][..., None]
            pm = stats["posmean"][t][:n].expand_as(bk)
            src = torch.where(ok, bk, pm)
            new = src[..., :ds] if grp_static else src[..., ds:]
        elif name in ("I12s_static_earlier_pos", "I12d_dyn_earlier_pos"):
            new = tgt[:, earlier]
        else:
            raise ValueError(name)
        if grp_static:
            c2 = torch.cat([new, cd], -1)
        else:
            c2 = torch.cat([cs, new], -1)
        out = grp.from_c(c2, st)
        if rec is not None:
            vm = valid
            delta = (out.float() - st.float())
            rec.setdefault(t, {"inj": 0.0, "xnorm": 0.0, "cos": 0.0, "upd": 0.0, "n": 0})
            r = rec[t]
            r["inj"] += float(delta.norm(dim=-1)[vm].sum())
            r["xnorm"] += float(out.float().norm(dim=-1)[vm].sum())
            r["cos"] += float(Fn.cosine_similarity(out.float(), st.float(), dim=-1)[vm].sum())
            r["upd"] += float((out.float() - info["x_prev"].float()).norm(dim=-1)[vm].sum())
            r["n"] += int(vm.sum())
        return out
    return hook


@torch.no_grad()
def interventions(m, grp, stats, es, bs=64, max_windows=None):
    WH = {"b1": {1}, "b2": {2}, "both": {1, 2}}
    names = ["I0"] + [f"{i}@{w}" for i in INTERV for w in WH]
    nd = es.n_docs
    nll = {k: np.zeros(nd) for k in names}
    kl = {k: 0.0 for k in names}
    agree = {k: 0.0 for k in names}
    recs = {k: {} for k in names}
    ntok = 0
    gen = torch.Generator(device=dev).manual_seed(7)
    nwin = len(es) if max_windows is None else min(len(es), max_windows)
    for s in range(0, nwin, bs):
        x, y = es.X[s:s + bs].to(dev), es.Y[s:s + bs].to(dev)
        k = len(x)
        valid = y >= 0
        dmap = es.doc_of[s:s + k]
        with ac():
            lg0, _ = m(x, bhook=lambda t, st, info: st)
        lp0 = torch.log_softmax(lg0.float(), -1)
        ntok += int(valid.sum())
        for name in names:
            if name == "I0":
                lp = lp0
            else:
                iv, w = name.split("@")
                hook = make_hook(iv, WH[w], grp, stats, x, valid, gen, recs[name])
                with ac():
                    lg, _ = m(x, bhook=hook)
                lp = torch.log_softmax(lg.float(), -1)
            tok_nll = Fn.nll_loss(lp.view(-1, lp.shape[-1]), y.view(-1), ignore_index=-100, reduction="none").view(y.shape)
            np.add.at(nll[name], dmap, tok_nll.sum(1).double().cpu().numpy())
            if name != "I0":
                klt = (lp0.exp() * (lp0 - lp)).sum(-1)
                kl[name] += float(klt[valid].sum())
                agree[name] += float((lp.argmax(-1) == lp0.argmax(-1))[valid].sum())
    out = {"ntok": ntok, "n_windows": nwin, "per_intervention": {}}
    I0 = nll["I0"].sum() / ntok
    for name in names:
        r = {"nll": float(nll[name].sum() / ntok), "dnll": float(nll[name].sum() / ntok - I0)}
        if name != "I0":
            r.update({"kl": kl[name] / ntok, "top1_agree": agree[name] / ntok})
            r["state_stats"] = {str(t): {kk: (v / max(1, d["n"]) if kk != "n" else v) for kk, v in d.items()}
                                for t, d in recs[name].items()}
        out["per_intervention"][name] = r
    return out, nll


def linear_cka(X, Y):
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    hsic = (X.t() @ Y).norm() ** 2
    return float(hsic / ((X.t() @ X).norm() * (Y.t() @ Y).norm()))


@torch.no_grad()
def representation(m, grp, es, n_windows=64, n_tok=8192, seed=3):
    x, y = es.X[:n_windows].to(dev), es.Y[:n_windows].to(dev)
    valid = y >= 0
    with ac():
        h, tr = m.hidden(x, trace=True, bhook=lambda t, st, info: st)
    T = m.arch.loops
    hs = [tr[f"h{t}"].float() for t in range(1, T + 1)]
    xs = [tr["h1"].float()] + [tr[f"x{t}"].float() for t in (1, 2)]      # states read by loops 2, 3, 4
    out = {"loops": T, "groups": {"r_dynamic": grp.r, "kind": grp.kind}}
    g = torch.Generator(device=dev).manual_seed(seed)
    sel = torch.nonzero(valid.flatten()).flatten()
    sel = sel[torch.randperm(len(sel), generator=g, device=dev)[:n_tok]]

    def parts(z):
        cs, cd = grp.split(z)
        return {"full": z, "static": cs, "dynamic": cd}
    for t in range(T):
        P1, Pt = parts(hs[0]), parts(hs[t])
        for gname in ("full", "static", "dynamic"):
            a, b = P1[gname], Pt[gname]
            out[f"cos_h1_h{t + 1}_{gname}"] = float(Fn.cosine_similarity(a, b, dim=-1)[valid].mean())
            out[f"cka_h1_h{t + 1}_{gname}"] = linear_cka(a.reshape(-1, a.shape[-1])[sel], b.reshape(-1, b.shape[-1])[sel])
            out[f"norm_h{t + 1}_{gname}"] = float(b.norm(dim=-1)[valid].mean())
    for i, z in enumerate(xs[1:], 1):              # boundary states vs the state read by the previous loop
        P, Q = parts(z), parts(xs[i - 1])
        for gname in ("full", "static", "dynamic"):
            out[f"relupd_x{i}_{gname}"] = float(((P[gname] - Q[gname]).norm(dim=-1) / Q[gname].norm(dim=-1).clamp_min(1e-6))[valid].mean())
    for t in range(1, T):                           # block output before the split vs the state passed on
        if f"x{t}" in tr:
            P, Q = parts(tr[f"h{t + 1}"].float()), parts(tr[f"x{t}"].float())
            for gname in ("full", "static", "dynamic"):
                out[f"discarded_update_h{t + 1}_{gname}"] = float(((P[gname] - Q[gname]).norm(dim=-1) /
                                                                  P[gname].norm(dim=-1).clamp_min(1e-6))[valid].mean())
    lpf = torch.log_softmax(m.logits(hs[-1]).float(), -1)
    for t in range(T):                              # logit lens: every loop output is post-norm (shared boundary norm)
        lp = torch.log_softmax(m.logits(hs[t]).float(), -1)
        out[f"lens_nll_h{t + 1}"] = float(Fn.nll_loss(lp.view(-1, lp.shape[-1]), y.view(-1), ignore_index=-100))
        out[f"lens_kl_final_h{t + 1}"] = float((lpf.exp() * (lpf - lp)).sum(-1)[valid].mean())
    # how the shared block reads / writes the two groups (weights; read weights include the RMSNorm gains)
    rd, wr = {"static": 0.0, "dynamic": 0.0}, {"static": 0.0, "dynamic": 0.0}
    for blk in m.stack.blocks:
        for lin, nrm in ((blk.qkv, blk.n1), (blk.gu, blk.n2)):
            Wr = (lin.weight.float() * nrm.weight.float()[None, :])          # out x d
            Cr = grp.to_c(Wr)                                                 # coordinates of the input space
            rd["static"] += float(Cr[:, :grp.ds].pow(2).sum())
            rd["dynamic"] += float(Cr[:, grp.ds:].pow(2).sum())
        for lin in (blk.o, blk.down):
            Cw = grp.to_c(lin.weight.float().t())                             # (in x d) coordinates of the output space
            wr["static"] += float(Cw[:, :grp.ds].pow(2).sum())
            wr["dynamic"] += float(Cw[:, grp.ds:].pow(2).sum())
    out["read_weight_energy_per_dim"] = {k: v / (grp.ds if k == "static" else grp.r) for k, v in rd.items()}
    out["write_weight_energy_per_dim"] = {k: v / (grp.ds if k == "static" else grp.r) for k, v in wr.items()}
    return out


def gradients(m, grp, es, n_batches=8, bs=32, seed=11):
    """Per-call gradient decomposition of the shared stack, boundary-state gradients by group, embedding gradient."""
    rng = np.random.default_rng(seed)
    idx_all = rng.permutation(len(es))[:n_batches * bs]
    names = [n for n, _ in m.stack.named_parameters()]
    layer_of = {n: (n.split(".")[1] if n.startswith("blocks.") else "final_norm") for n in names}
    res = {"cos": [], "norm": [], "cos_layer": {}, "sum_check_rel": [], "bound_grad": [], "emb_grad_norm": []}
    m.train()
    for bi in range(n_batches):
        idx = idx_all[bi * bs:(bi + 1) * bs]
        x, y = es.X[idx].to(dev), es.Y[idx].to(dev)
        m.zero_grad(set_to_none=True)
        with ac():
            loss, per = per_call_grads(m, x, y)
        G = [flat(g, names) for g in per]
        T = len(G)
        res["norm"].append([float(g.norm()) for g in G])
        res["cos"].append([[cos(G[i], G[j]) for j in range(T)] for i in range(T)])
        for L in sorted(set(layer_of.values())):
            nl = [n for n in names if layer_of[n] == L]
            Gl = [flat(g, nl) for g in per]
            res["cos_layer"].setdefault(L, []).append([[cos(Gl[i], Gl[j]) for j in range(T)] for i in range(T)])
            res.setdefault("norm_layer", {}).setdefault(L, []).append([float(g.double().norm()) for g in Gl])
        emb_g = m.emb.weight.grad
        res["emb_grad_norm"].append(float(emb_g.norm()) if emb_g is not None else None)
        # reference total gradient (ordinary backward, same batch) for the sum check
        m.zero_grad(set_to_none=True)
        with ac():
            l2, _, _ = m(x, y)
        l2.backward()
        tot = flat({n: p.grad for n, p in m.stack.named_parameters()}, names).double()
        res["sum_check_rel"].append(float((sum(g.double() for g in G) - tot).norm() / tot.norm()))
        m.zero_grad(set_to_none=True)                # rerun noise of the ordinary backward (same batch)
        with ac():
            l2b, _, _ = m(x, y)
        l2b.backward()
        tot2 = flat({n: p.grad for n, p in m.stack.named_parameters()}, names).double()
        res.setdefault("rerun_noise_rel", []).append(float((tot2 - tot).norm() / tot.norm()))
        # boundary-state gradients split by group
        m.zero_grad(set_to_none=True)
        leaves = {}

        def hook(t, st, info):
            st = st.detach().requires_grad_(True)
            leaves[t] = st
            return st
        bg = {}
        for t0 in (1, 2):
            leaves.clear()

            def h1(t, st, info, t0=t0):
                return hook(t, st, info) if t == t0 else st
            with ac():
                l3, _, _ = m(x, y, bhook=h1)
            l3.backward()
            gs, gd = grp.split(leaves[t0].grad.float())
            valid = (y >= 0)
            bg[f"b{t0}"] = {"static_rms_per_dim": float(gs[valid].pow(2).mean().sqrt()), "dynamic_rms_per_dim":
                            float(gd[valid].pow(2).mean().sqrt()), "full_norm": float(leaves[t0].grad.float()[valid].norm(dim=-1).mean())}
            m.zero_grad(set_to_none=True)
        res["bound_grad"].append(bg)
    m.eval()
    out = {"n_batches": n_batches, "batch": f"{bs}x512", "calls": len(res["norm"][0])}
    out["cos_mean"] = np.mean(res["cos"], 0).tolist()
    out["cos_sd"] = np.std(res["cos"], 0).tolist()
    out["norm_mean"] = np.mean(res["norm"], 0).tolist()
    out["cos_layer_mean"] = {L: np.mean(v, 0).tolist() for L, v in res["cos_layer"].items()}
    out["norm_layer_mean"] = {L: np.mean(v, 0).tolist() for L, v in res["norm_layer"].items()}
    out["sum_check_rel"] = res["sum_check_rel"]
    out["rerun_noise_rel"] = res.get("rerun_noise_rel")
    out["emb_grad_norm_mean"] = float(np.mean([v for v in res["emb_grad_norm"] if v is not None])) if any(res["emb_grad_norm"]) else None
    out["bound_grad"] = {k: {kk: float(np.mean([b[k][kk] for b in res["bound_grad"]])) for kk in res["bound_grad"][0][k]}
                         for k in res["bound_grad"][0]}
    out["raw"] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["interv", "repr", "grads", "all"])
    ap.add_argument("--models", required=True, help="name=ckpt,name=ckpt,...")
    ap.add_argument("--set", default="confirm4")
    ap.add_argument("--stat", default="stat4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-windows", type=int, default=None)
    ap.add_argument("--freeze", default=None, help="verify checkpoint sha256 against this freeze file")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--stat-windows", type=int, default=4000)
    ap.add_argument("--grad-batches", type=int, default=8)
    ap.add_argument("--grad-bs", type=int, default=32)
    ap.add_argument("--repr-windows", type=int, default=64)
    a = ap.parse_args()
    global dev
    dev = a.device
    out_dir = RES4 / a.out
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = ROOT / "cache" / "pilot_v4" / "mech" / a.out
    cache.mkdir(parents=True, exist_ok=True)
    es = EvalSet(a.set)
    st = EvalSet(a.stat)
    frozen = {}
    if a.freeze:
        import hashlib
        fz = json.loads(Path(a.freeze).read_text())
        frozen = {str(Path(e["ckpt"]).resolve()): e["ckpt_sha256"] for e in fz["models"] + fz.get("mech_ckpts", [])}
    for spec in a.models.split(","):
        name, ckpt = spec.split("=")
        if a.freeze:
            h = hashlib.sha256(open(ckpt, "rb").read()).hexdigest()
            assert frozen.get(str(Path(ckpt).resolve())) == h, f"{name}: checkpoint not frozen or hash mismatch"
        t0 = time.time()
        res = {"name": name, "ckpt": ckpt, "set": a.set, "stat": a.stat}
        if a.what in ("interv", "all"):
            m = load(ckpt)
            grp = Groups(m)
            stats = collect_stats(m, grp, st, bs=a.bs, max_windows=a.stat_windows)
            res["stats_windows"] = stats["n_windows"]
            r, nll = interventions(m, grp, stats, es, bs=a.bs, max_windows=a.max_windows)
            res["interventions"] = r
            np.savez(cache / f"{name}_interv_perdoc.npz", ntok_doc=es.ntok_doc, **{k.replace("@", "__"): v for k, v in nll.items()})
            del m
        if a.what in ("repr", "all"):
            m = load(ckpt)
            res["repr"] = representation(m, Groups(m), es, n_windows=a.repr_windows)
            del m
        if a.what in ("grads", "all"):
            m = load(ckpt, compile_=False)
            res["grads"] = gradients(m, Groups(m), st, n_batches=a.grad_batches, bs=a.grad_bs)
            del m
        if dev == "cuda":
            torch.cuda.empty_cache()
        res["elapsed_s"] = time.time() - t0
        (out_dir / f"{name}_{a.what}.json").write_text(json.dumps(res, indent=1, default=float))
        msg = {k: v for k, v in res.items() if k in ("name", "elapsed_s")}
        if "interventions" in res:
            pi = res["interventions"]["per_intervention"]
            msg["dnll"] = {k: round(v["dnll"], 4) for k, v in pi.items() if k.endswith("@both") or k == "I0"}
        print(json.dumps(msg), flush=True)


if __name__ == "__main__":
    main()
