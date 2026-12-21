"""Stage 32 mechanism (GPU). PILOT_V5_PLAN.md §10.

    scripts/v5_mechanism.py probe --models NAME=CKPT,... --out mechanism/probe [--freeze configs/pilot_v5/confirm.json]
    scripts/v5_mechanism.py donor --models NAME=CKPT,... --out mechanism/donor --freeze configs/pilot_v5/confirm.json

Readout stages (states at a token position): e (embedding), b = h1 (loop-1 output), y1 = h2 (loop-2 output, before the
boundary-1 split), x1 (state after boundary 1), y2 = h3, x2, h4 (final). For A (no boundary) x1 = y1 and x2 = y2.
Channel groups (all 256-d except full): static / dynamic = coordinates kept at b / updated at the boundary
  S (v4 S256): dyn_mask;  R, H (v5): the S256 reference split (m_s256; for R this is only a reference, R updates all
  channels);  O: m1 for e, b, y1, x1 and m2 for y2, x2, h4;  A: none.
  rand_a / rand_b: a fixed random equal-size partition (seed 1234) for every model (the "A4 random split" control);
  full (512) and pca256 (top-256 PCA of full, fit on probe-train) as references.
probe: P1 current token, P2 previous token, P3 next token (top-1000 tokens of probe-train; <= 200 / 50 / 50 samples per
  class in train / dev / test), P4 current-token frequency bucket (5 equal-mass buckets), P5 position bucket (8 x 64)
  (<= 4000 / 1000 / 1000 per class), on probe5 split 60/20/20 by document (seed 2026122132); P6 word sense (frozen
  lexicon configs/pilot_v5/sense_lexicon.json): keyword-disjoint (per word, half 1 <-> half 2) and lexical-item-disjoint
  (attribute, word group 1 <-> 2). Multinomial logistic regression on standardised features, full-batch L-BFGS,
  L2 in {1e-1, 1e-2, 1e-3, 1e-4} (warm-started path) chosen on probe-dev accuracy, the same rule for every group.
  Per-sample test correctness is saved (doc bootstrap and paired comparisons are done on CPU by v5_analyze_mech.py).
donor (2 x 2): receivers = positions of confirm5 windows; donors = positions of stat5 windows with the same position
  bucket: D1 same token + similar context, D2 same token + different context, D3 different token (same frequency bucket)
  + similar context, D4 different token + different context. Context similarity = cosine of TF-IDF bags of the 32
  tokens BEFORE the position (target excluded; IDF from stat5); similar = top 10 % of candidates, different = bottom
  50 %. The receiver's channel group (static, dynamic, rand_a) is replaced at both boundaries by the donor's group at
  the same boundary, rescaled to the receiver's group norm; raw and applied perturbation norms are recorded.
  Outcome: ΔNLL of the prediction at the position, and the mean ΔNLL over the next 16 positions.
"""
import argparse
import hashlib
import json
import os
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
from looprank.pretrain.train import RES5  # noqa: E402

dev = os.environ.get("V5_MECH_DEVICE", "cuda")      # "cpu" only for the unit test of the probe solvers
SEED = 2026122132
STAGES = ["e", "b", "y1", "x1", "y2", "x2", "h4"]
LAMS = [1e-1, 1e-2, 1e-3, 1e-4]
FIT_STAGES = list(STAGES)          # --stages restricts the probe fits (states are still traced at every stage)
TOPK = 1000
CAP_TOK = (200, 50, 50)
CAP_BKT = (4000, 1000, 1000)
SEQ = 512


def ac():
    return torch.autocast(dev, dtype=torch.bfloat16)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def load(ckpt):
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = sd["cfg"]
    m = LoopLM(LMConfig(**cfg["lm"]), ArchConfig(**cfg["arch"]), seed=cfg["seed"])
    m.load_state_dict(sd["model"])
    m = m.to(dev).eval()
    if os.environ.get("V5_MECH_COMPILE", "1") != "0":    # "0" only for the CPU smoke test
        m.stack_fn = torch.compile(m.stack, dynamic=False)
    return m


def channel_groups(m):
    """stage -> {group: index tensor}"""
    d = m.cfg.d
    g = torch.Generator().manual_seed(1234)
    p = torch.randperm(d, generator=g)
    base = {"full": torch.arange(d), "rand_a": torch.sort(p[:d // 2])[0], "rand_b": torch.sort(p[d // 2:])[0]}
    k = m.arch.kind
    out = {}
    for st in STAGES:
        dyn = None
        if k == "S":
            dyn = m.dyn_mask
        elif k == "O":
            dyn = m.m1 if st in ("e", "b", "y1", "x1") else m.m2
        elif k in ("R", "H"):
            dyn = m.m_s256
        gr = dict(base)
        if dyn is not None:
            dyn = dyn.cpu()
            gr["static"] = torch.nonzero(~dyn).flatten()
            gr["dynamic"] = torch.nonzero(dyn).flatten()
        out[st] = {n: v.to(dev) for n, v in gr.items()}
    return out


def _ident(t, st, info):
    return st


@torch.no_grad()
def _trace(m, x):
    with ac():
        e = m.emb(x)
        _, tr = m(x, trace=True, bhook=_ident)       # identity hook: every kind takes the v4 / v5 traced path
    return {"e": e, "b": tr["h1"], "y1": tr["h2"], "x1": tr.get("x1", tr["h2"]), "y2": tr["h3"],
            "x2": tr.get("x2", tr["h3"]), "h4": tr["h4"]}


@torch.no_grad()
def states_at(m, X, pos, bs=64):
    """X [N, 512] token windows, pos [N] positions -> {stage: [N, d] float16} (one position per window)."""
    out = {s: [] for s in STAGES}
    for i in range(0, len(X), bs):
        x = X[i:i + bs].to(dev)
        p = torch.as_tensor(pos[i:i + bs], device=dev)
        r = torch.arange(len(x), device=dev)
        st = _trace(m, x)
        for s in STAGES:
            out[s].append(st[s][r, p].float().half())
    return {s: torch.cat(v) for s, v in out.items()}


@torch.no_grad()
def states_at_pairs(m, Xall, w, p, bs=64):
    """(window, position) pairs over the windows Xall [W, 512]: every needed window is run once.
    Returns {stage: [len(w), d] float16} in the order of the pairs."""
    uw, inv = np.unique(w, return_inverse=True)
    out = {s: torch.zeros(len(w), m.cfg.d, dtype=torch.float16, device=dev) for s in STAGES}
    order = np.argsort(inv, kind="stable")
    inv_s = inv[order]
    for i in range(0, len(uw), bs):
        x = Xall[uw[i:i + bs]].to(dev)
        lo, hi = np.searchsorted(inv_s, i), np.searchsorted(inv_s, min(i + bs, len(uw)))
        sel = order[lo:hi]
        rows = torch.as_tensor(inv[sel] - i, device=dev)
        cols = torch.as_tensor(p[sel], device=dev)
        dst = torch.as_tensor(sel, device=dev)
        st = _trace(m, x)
        for s in STAGES:
            out[s][dst] = st[s][rows, cols].float().half()
    return out


# ------------------------------------------------------------------------------------------------ probe data
def probe_data(es):
    rng = np.random.default_rng(SEED)
    nd = es.n_docs
    perm = rng.permutation(nd)
    split_doc = np.zeros(nd, np.int64)
    split_doc[perm[int(0.6 * nd):int(0.8 * nd)]] = 1
    split_doc[perm[int(0.8 * nd):]] = 2
    X, Y = es.X.numpy(), es.Y.numpy()
    w, p = np.nonzero(Y >= 0)
    cur, nxt = X[w, p], Y[w, p]
    prev = np.where(p >= 1, X[w, np.maximum(p - 1, 0)], -1)
    doc = es.doc_of[w]
    sp = split_doc[doc]
    V = int(max(X.max(), Y.max())) + 1
    cnt = np.bincount(cur[sp == 0], minlength=V)
    top = np.argsort(-cnt, kind="stable")[:TOPK]
    is_top = np.zeros(V, bool)
    is_top[top] = True
    logc = np.log(cnt[cur] + 1.0)
    edges = np.quantile(logc[sp == 0], [0.2, 0.4, 0.6, 0.8])
    fb = np.searchsorted(edges, logc, side="right")
    tasks = {"P1_cur": (cur, is_top[cur], CAP_TOK), "P2_prev": (prev, (prev >= 0) & is_top[np.maximum(prev, 0)], CAP_TOK),
             "P3_next": (nxt, is_top[nxt], CAP_TOK), "P4_freq": (fb, np.ones_like(fb, bool), CAP_BKT),
             "P5_pos": (p // 64, np.ones_like(p, bool), CAP_BKT)}
    sel = {}
    for t, (lab, ok, caps) in tasks.items():
        sel[t] = {}
        for s in (0, 1, 2):
            idx = np.flatnonzero(ok & (sp == s))
            idx = idx[rng.permutation(len(idx))]
            labs = lab[idx]
            # keep the first `cap` occurrences of each class (random order)
            order = np.argsort(labs, kind="stable")
            ls = labs[order]
            first = np.searchsorted(ls, ls, side="left")
            rank = np.arange(len(ls)) - first
            keep = order[rank < caps[s]]
            sel[t][s] = np.sort(idx[keep])
    U = np.unique(np.concatenate([v for t in sel for v in sel[t].values()]))
    pos_u = {int(u): i for i, u in enumerate(U)}
    meta = {"w": w[U], "p": p[U], "doc": doc[U], "U": U}
    lab_all = {t: tasks[t][0] for t in tasks}
    return sel, meta, lab_all, pos_u, {"top": top, "freq_edges": edges, "split_doc": split_doc}


def fit_probe(F, ytr, ydv, tr, dv, te, n_cls):
    """F: [N, k] float (GPU). Returns dict with chosen lam, dev acc, test predictions."""
    Xtr, Xdv, Xte = F[tr].float(), F[dv].float(), F[te].float()
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-5
    Xtr, Xdv, Xte = (Xtr - mu) / sd, (Xdv - mu) / sd, (Xte - mu) / sd
    W = torch.zeros(Xtr.shape[1], n_cls, device=dev, requires_grad=True)
    b = torch.zeros(n_cls, device=dev, requires_grad=True)
    best = None
    for lam in LAMS:
        opt = torch.optim.LBFGS([W, b], lr=1, max_iter=100, history_size=20, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-7, tolerance_change=1e-10)

        def closure():
            opt.zero_grad()
            loss = Fn.cross_entropy(Xtr @ W + b, ytr) + 0.5 * lam * (W * W).sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            acc = float(((Xdv @ W + b).argmax(1) == ydv).float().mean())
            if best is None or acc > best["dev_acc"]:
                best = {"lam": lam, "dev_acc": acc, "pred": (Xte @ W + b).argmax(1).cpu().numpy()}
    return best


def run_probe(m, name, es, pdat, sense, out_dir):
    sel, meta, lab_all, pos_u, info = pdat
    t0 = time.time()
    S = states_at_pairs(m, es.X, meta["w"], meta["p"])
    grp = channel_groups(m)
    res = {"tasks": {}, "sense": {}}
    corr = {}
    for t in sel:
        idx = {s: np.array([pos_u[int(u)] for u in sel[t][s]]) for s in (0, 1, 2)}
        labs = lab_all[t]
        y = {s: labs[sel[t][s]] for s in (0, 1, 2)}
        classes, yi = np.unique(np.concatenate([y[0], y[1], y[2]]), return_inverse=True)
        n0, n1 = len(y[0]), len(y[1])
        yt = {0: yi[:n0], 1: yi[n0:n0 + n1], 2: yi[n0 + n1:]}
        ytr, ydv = (torch.as_tensor(yt[s], device=dev) for s in (0, 1))
        tr_i, dv_i, te_i = (torch.as_tensor(idx[s], device=dev) for s in (0, 1, 2))
        res["tasks"][t] = {"n": {"train": int(n0), "dev": int(n1), "test": int(len(yt[2]))},
                           "n_classes": int(len(classes)), "fits": {}}
        for st in FIT_STAGES:
            if m.arch.kind == "A" and st in ("x1", "x2"):
                continue
            for gname, gi in grp[st].items():
                F = S[st][:, gi]
                fits = [(gname, F)]
                if gname == "full":
                    Xtr = F[tr_i].float()
                    mu = Xtr.mean(0)
                    _, _, Vh = torch.linalg.svd(Xtr - mu, full_matrices=False)
                    fits.append(("pca256", (F.float() - mu) @ Vh[:256].t()))
                for gn, FF in fits:
                    r = fit_probe(FF, ytr, ydv, tr_i, dv_i, te_i, len(classes))
                    c = r["pred"] == yt[2]
                    corr[f"{t}|{st}|{gn}"] = c
                    per_cls = np.bincount(yt[2], weights=c, minlength=len(classes)) / np.maximum(
                        np.bincount(yt[2], minlength=len(classes)), 1)
                    present = np.bincount(yt[2], minlength=len(classes)) > 0
                    res["tasks"][t]["fits"][f"{st}|{gn}"] = {"micro": float(c.mean()), "macro": float(per_cls[present].mean()),
                                                           "lam": r["lam"], "dev_acc": r["dev_acc"]}
        print(f"{name} {t} done {time.time() - t0:.0f}s", flush=True)
    test_meta = {t: {"doc": meta["doc"][np.array([pos_u[int(u)] for u in sel[t][2]])],
                     "label": lab_all[t][sel[t][2]]} for t in sel}
    # ---------------------------------------------------------------- P6 word sense
    if sense is not None:
        lexj, Xs, ps, smp = sense
        Ss = states_at(m, Xs, ps)
        res["sense"] = run_sense(Ss, grp, lexj, smp, corr)
        del Ss
    np.savez_compressed(out_dir / f"{name}_probe_correct.npz", **{k: v.astype(bool) for k, v in corr.items()},
                        **{f"META|{t}|doc": v["doc"] for t, v in test_meta.items()},
                        **{f"META|{t}|label": v["label"] for t, v in test_meta.items()})
    res["elapsed_s"] = time.time() - t0
    return res


def sense_inputs(es_tokens, offs_abs, smp):
    """windows ending at each sample's target: tokens [abs - pos, abs], right-padded to 512."""
    n = len(smp["abs_idx"])
    X = np.zeros((n, SEQ), np.int64)
    for i in range(n):
        a, p = int(smp["abs_idx"][i]), int(smp["pos"][i])
        X[i, :p + 1] = es_tokens[a - p:a + 1]
    return torch.from_numpy(X), smp["pos"].astype(np.int64)


def fit_probe_blocks(F, blocks, n_cls=2, max_iter=300):
    """Several independent multinomial logistic probes solved jointly (block-separable objective: the sum over blocks of
    each block's mean cross-entropy + its own L2 term, so the joint minimiser equals the separate minimisers). Each
    block: dict(tr, dv, te index arrays into F, y full label array (np)). Features standardised per block on its train
    split; lambda chosen per block on its dev accuracy. Returns a list of test predictions (np), one per block."""
    nb = len(blocks)

    def cat(key):
        idx = np.concatenate([b[key] for b in blocks])
        bid = np.concatenate([np.full(len(b[key]), q) for q, b in enumerate(blocks)])
        y = np.concatenate([b["y"][b[key]] for b in blocks])
        return (torch.as_tensor(idx, device=dev), torch.as_tensor(bid, device=dev), torch.as_tensor(y, device=dev))
    (itr, btr, ytr), (idv, bdv, ydv), (ite, bte, yte) = cat("tr"), cat("dv"), cat("te")
    k = F.shape[1]
    Xtr = F[itr].float()
    ntr = torch.bincount(btr, minlength=nb).float()
    mu = torch.zeros(nb, k, device=dev).index_add_(0, btr, Xtr) / ntr[:, None]
    var = torch.zeros(nb, k, device=dev).index_add_(0, btr, (Xtr - mu[btr]) ** 2) / (ntr[:, None] - 1).clamp(min=1)
    sd = var.sqrt() + 1e-5
    Z = {"tr": (Xtr - mu[btr]) / sd[btr], "dv": (F[idv].float() - mu[bdv]) / sd[bdv], "te": (F[ite].float() - mu[bte]) / sd[bte]}
    W = torch.zeros(k, nb * n_cls, device=dev, requires_grad=True)
    b = torch.zeros(nb * n_cls, device=dev, requires_grad=True)

    def logits(X, bid):
        out = (X @ W + b).view(len(X), nb, n_cls)
        return out[torch.arange(len(X), device=dev), bid]
    wtr = (1.0 / ntr)[btr]
    best_acc = torch.full((nb,), -1.0, device=dev)
    best_pred = torch.zeros(len(ite), dtype=torch.long, device=dev)
    for lam in LAMS:
        opt = torch.optim.LBFGS([W, b], lr=1, max_iter=max_iter, history_size=20, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-7, tolerance_change=1e-10)

        def closure():
            opt.zero_grad()
            ce = Fn.cross_entropy(logits(Z["tr"], btr), ytr, reduction="none")
            loss = (ce * wtr).sum() + 0.5 * lam * (W * W).sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            ok = (logits(Z["dv"], bdv).argmax(1) == ydv).float()
            acc = torch.zeros(nb, device=dev).index_add_(0, bdv, ok) / torch.bincount(bdv, minlength=nb).float()
            better = acc > best_acc
            best_acc = torch.where(better, acc, best_acc)
            pt = logits(Z["te"], bte).argmax(1)
            best_pred = torch.where(better[bte], pt, best_pred)
    best_pred = best_pred.cpu().numpy()
    bte = bte.cpu().numpy()
    return [best_pred[bte == q] for q in range(nb)]


def run_sense(Ss, grp, lexj, smp, corr):
    """P6 (see module docstring). Train/dev splits are fixed per (word, direction) for every stage, group and model."""
    out = {"keyword_disjoint": {}, "lexical_item_disjoint": {}, "solver": "joint block-separable L-BFGS (fit_probe_blocks)"}
    words = lexj["words_index"]
    kw_blocks = []
    for wi in np.unique(smp["word"]):
        for htr, hte in ((1, 2), (2, 1)):
            tr = np.flatnonzero((smp["word"] == wi) & (smp["half"] == htr))
            te = np.flatnonzero((smp["word"] == wi) & (smp["half"] == hte))
            tr = tr[np.random.default_rng(SEED + 6 + 100 * int(wi) + htr).permutation(len(tr))]
            k = len(tr) // 4
            kw_blocks.append({"wi": int(wi), "tr": tr[k:], "dv": tr[:k], "te": te, "y": smp["sense"]})
    okm = smp["attribute"] >= 0
    lx_blocks = []
    for gtr, gte in ((1, 2), (2, 1)):
        tr = np.flatnonzero(okm & (smp["word_group"] == gtr))
        te = np.flatnonzero(okm & (smp["word_group"] == gte))
        tr = tr[np.random.default_rng(SEED + 7 + gtr).permutation(len(tr))]
        k = len(tr) // 4
        lx_blocks.append({"tr": tr[k:], "dv": tr[:k], "te": te, "y": smp["attribute"].clip(0)})
    for st in FIT_STAGES:
        for gname, gi in grp[st].items():
            F = Ss[st][:, gi]
            preds = fit_probe_blocks(F, kw_blocks)
            allc = np.zeros(len(smp["word"]), bool)
            per = {}
            for blk, pr in zip(kw_blocks, preds):
                c = pr == smp["sense"][blk["te"]]
                allc[blk["te"]] = c
                per.setdefault(words[blk["wi"]], []).append(float(c.mean()))
            accs = {w_: float(np.mean(v)) for w_, v in per.items()}
            corr[f"P6_kw|{st}|{gname}"] = allc
            out["keyword_disjoint"][f"{st}|{gname}"] = {"macro_over_words": float(np.mean(list(accs.values()))),
                                                         "per_word": accs}
            if okm.sum() > 0:
                preds = fit_probe_blocks(F, lx_blocks)
                cl = np.zeros(len(smp["word"]), bool)
                a = []
                for blk, pr in zip(lx_blocks, preds):
                    c = pr == smp["attribute"][blk["te"]]
                    cl[blk["te"]] = c
                    a.append(float(c.mean()))
                corr[f"P6_lex|{st}|{gname}"] = cl
                out["lexical_item_disjoint"][f"{st}|{gname}"] = {"acc": float(np.mean(a)), "per_direction": a}
    hk = out["keyword_disjoint"].get("h4|full", {}).get("macro_over_words")
    out["base_capability_check"] = {"h4_full_keyword_disjoint_macro": hk, "threshold": 0.60,
                                    "passed": bool(hk is not None and hk >= 0.60)}
    return out


# ------------------------------------------------------------------------------------------------ donor 2 x 2
def tfidf_prefix(Xw, w, pos, idf, L=32):
    """sparse (CSR) TF-IDF bags of Xw[w_i, pos_i - L : pos_i] (L2-normalised rows); pos >= L."""
    from scipy.sparse import csr_matrix
    n = len(pos)
    cols = Xw[w[:, None], pos[:, None] - L + np.arange(L)[None, :]]
    rows = np.repeat(np.arange(n), L)
    M = csr_matrix((np.ones(n * L), (rows, cols.ravel())), shape=(n, len(idf)))
    M.sum_duplicates()
    M = M.multiply(idf[None, :]).tocsr()
    nrm = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel()) + 1e-12
    return csr_matrix(M.multiply(1.0 / nrm[:, None]))


def donor_design(rec_es, don_es, n_rec=3000, L=32):
    rng = np.random.default_rng(SEED + 32)
    Xd, Yd = don_es.X.numpy(), don_es.Y.numpy()
    wd, pd = np.nonzero((Yd >= 0) & (np.arange(SEQ)[None, :] >= L))
    td = Xd[wd, pd]
    V = LMConfig().vocab
    cnt = np.bincount(Xd[Yd >= 0], minlength=V)
    dfreq = np.zeros(V)
    for w in range(len(Xd)):
        dfreq[np.unique(Xd[w])] += 1
    idf = np.log((1 + len(Xd)) / (1 + dfreq)) + 1
    logc = np.log(cnt + 1.0)
    edges = np.quantile(logc[td], [0.2, 0.4, 0.6, 0.8])
    fbk = np.searchsorted(edges, logc, side="right")
    pbk_d = pd // 64
    Mdon = tfidf_prefix(Xd, wd, pd, idf, L)            # every candidate donor position, once
    # receivers: confirm-set positions whose token has >= 40 donor occurrences in the same position bucket
    Xr, Yr = rec_es.X.numpy(), rec_es.Y.numpy()
    ok_next = np.zeros_like(Yr, bool)
    ok_next[:, :SEQ - 16] = Yr[:, 16:] >= 0                 # labels valid through p + 16 (padding only at the end)
    wr, pr = np.nonzero((Yr >= 0) & ok_next & (np.arange(SEQ)[None, :] >= L))
    tr_ = Xr[wr, pr]
    key_d = td.astype(np.int64) * 8 + pbk_d
    kc = np.bincount(key_d, minlength=V * 8)
    ok = kc[tr_.astype(np.int64) * 8 + pr // 64] >= 40
    cand = np.flatnonzero(ok)
    pick = np.sort(rng.choice(cand, min(n_rec, len(cand)), replace=False))
    wr, pr, tr_ = wr[pick], pr[pick], tr_[pick]
    order_d = np.argsort(key_d, kind="stable")
    ks = key_d[order_d]
    # group donors by (frequency bucket, position bucket) for different-token donors
    key_f = fbk[td] * 8 + pbk_d
    order_f = np.argsort(key_f, kind="stable")
    kfs = key_f[order_f]
    rows = []
    Mrec = tfidf_prefix(Xr, wr, pr, idf, L)
    for i in range(len(pick)):
        rv = Mrec[i]
        k = int(tr_[i]) * 8 + pr[i] // 64
        same = order_d[np.searchsorted(ks, k):np.searchsorted(ks, k, side="right")]
        if len(same) > 2000:
            same = rng.choice(same, 2000, replace=False)
        kf = int(fbk[tr_[i]]) * 8 + pr[i] // 64
        diff = order_f[np.searchsorted(kfs, kf):np.searchsorted(kfs, kf, side="right")]
        diff = diff[td[diff] != tr_[i]]
        if len(diff) > 2000:
            diff = rng.choice(diff, 2000, replace=False)
        ent = {"w": int(wr[i]), "p": int(pr[i]), "tok": int(tr_[i])}
        for lab, pool in (("same", same), ("diff", diff)):
            if len(pool) < 20:
                ent = None
                break
            cs = np.asarray((Mdon[pool] @ rv.T).todense()).ravel()
            o = np.argsort(-cs, kind="stable")
            hi = o[:max(1, len(o) // 10)]
            lo = o[len(o) // 2:]
            a, b = rng.choice(hi), rng.choice(lo)
            ent[f"{lab}_sim"] = (int(wd[pool[a]]), int(pd[pool[a]]), float(cs[a]))
            ent[f"{lab}_dif"] = (int(wd[pool[b]]), int(pd[pool[b]]), float(cs[b]))
        if ent is not None:
            rows.append(ent)
    return rows, {"freq_edges": edges.tolist(), "n_candidates": int(len(cand)), "L": L}


@torch.no_grad()
def run_donor(m, name, rec_es, don_es, design, bs=64):
    grp = channel_groups(m)
    gnames = [g for g in ("static", "dynamic", "rand_a") if g in grp["x1"]]
    D = {"D1": "same_sim", "D2": "same_dif", "D3": "diff_sim", "D4": "diff_dif"}
    n = len(design)
    # donor states at both boundaries
    don_states = {}
    for dk, key in D.items():
        X = don_es.X[[r[key][0] for r in design]]
        pos = np.array([r[key][1] for r in design])
        S = states_at(m, X, pos)
        don_states[dk] = {1: S["x1"].float(), 2: S["x2"].float()}
    Xr = rec_es.X[[r["w"] for r in design]]
    Yr = rec_es.Y[[r["w"] for r in design]]
    pr = torch.as_tensor([r["p"] for r in design], device=dev)
    out = {"dnll_pos": {}, "dnll_next16": {}, "pert_raw": {}, "pert_applied": {}}
    base_pos, base_next = [], []
    res_pos = {(dk, g): [] for dk in D for g in gnames}
    res_next = {(dk, g): [] for dk in D for g in gnames}
    praw = {(dk, g): [] for dk in D for g in gnames}
    papp = {(dk, g): [] for dk in D for g in gnames}

    def nll_at(lg, y, p):
        lp = torch.log_softmax(lg.float(), -1)
        tok = -lp.gather(-1, y.clamp_min(0)[..., None])[..., 0]
        r = torch.arange(len(y), device=dev)
        at = tok[r, p]
        nxt = torch.stack([tok[r, p + j] for j in range(1, 17)], 1).mean(1)
        return at, nxt
    for i in range(0, n, bs):
        x, y, p = Xr[i:i + bs].to(dev), Yr[i:i + bs].to(dev), pr[i:i + bs]
        r = torch.arange(len(x), device=dev)
        with ac():
            lg, _ = m(x)
        a0, n0 = nll_at(lg, y, p)
        base_pos.append(a0.cpu())
        base_next.append(n0.cpu())
        for dk in D:
            for g in gnames:
                rec = {}

                def hook(t, st, info, dk=dk, g=g, rec=rec):
                    gi = grp["x1" if t == 1 else "x2"][g]
                    cur = st[r, p][:, gi].float()
                    src = don_states[dk][t][i:i + bs][:, gi]
                    new = src / (src.norm(dim=-1, keepdim=True) + 1e-6) * cur.norm(dim=-1, keepdim=True)
                    rec.setdefault("raw", []).append((src - cur).norm(dim=-1))
                    rec.setdefault("app", []).append((new - cur).norm(dim=-1))
                    st = st.clone()
                    rows = st[r, p]
                    rows[:, gi] = new.to(st.dtype)
                    st[r, p] = rows
                    return st
                with ac():
                    lg, _ = m(x, bhook=hook)
                a1, n1 = nll_at(lg, y, p)
                res_pos[(dk, g)].append((a1 - a0).cpu())
                res_next[(dk, g)].append((n1 - n0).cpu())
                praw[(dk, g)].append(torch.stack(rec["raw"], 1).mean(1).cpu())
                papp[(dk, g)].append(torch.stack(rec["app"], 1).mean(1).cpu())
    arr = {}
    for (dk, g) in res_pos:
        arr[f"{dk}|{g}|dnll_pos"] = torch.cat(res_pos[(dk, g)]).numpy()
        arr[f"{dk}|{g}|dnll_next16"] = torch.cat(res_next[(dk, g)]).numpy()
        arr[f"{dk}|{g}|pert_raw"] = torch.cat(praw[(dk, g)]).numpy()
        arr[f"{dk}|{g}|pert_applied"] = torch.cat(papp[(dk, g)]).numpy()
    arr["base_nll_pos"] = torch.cat(base_pos).numpy()
    arr["base_nll_next16"] = torch.cat(base_next).numpy()
    summ = {k: float(v.mean()) for k, v in arr.items()}
    return arr, summ, gnames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["probe", "donor"])
    ap.add_argument("--models", required=True, help="name=ckpt,name=ckpt,...")
    ap.add_argument("--out", required=True)
    ap.add_argument("--freeze", default=None, help="verify checkpoint (and data) sha256 against this freeze file")
    ap.add_argument("--no-sense", action="store_true")
    ap.add_argument("--n-rec", type=int, default=3000)
    ap.add_argument("--rec-set", default="confirm5")
    ap.add_argument("--don-set", default="stat5")
    ap.add_argument("--stages", default=",".join(STAGES), help="probe-fit stages (A models use y1/y2 for x1/x2)")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="donor code test without a freeze: never on confirm5 / cross5")
    a = ap.parse_args()
    FIT_STAGES[:] = [st for st in a.stages.split(",") if st]
    assert set(FIT_STAGES) <= set(STAGES), FIT_STAGES
    out_dir = RES5 / a.out
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen = {}
    if a.freeze:
        fz = json.loads(Path(a.freeze).read_text())
        frozen = {str(Path(e["ckpt"]).resolve()): e["ckpt_sha256"] for e in fz["models"] + fz.get("mech_ckpts", [])}
    torch.backends.cuda.matmul.allow_tf32 = True
    if a.what == "probe":
        es = EvalSet("probe5")
        pdat = probe_data(es)
        sense = None
        if not a.no_sense:
            lexj = json.loads((ROOT / "configs" / "pilot_v5" / "sense_lexicon.json").read_text())
            sp = ROOT / lexj["samples_file"]
            assert sha256(sp) == lexj["samples_sha256"], "sense samples changed after the freeze"
            smp = dict(np.load(sp))
            z = np.load(ROOT / lexj["source"]["sense5"])
            Xs, ps = sense_inputs(z["tokens"], z["offsets"], smp)
            sense = (lexj, Xs, ps, smp)
        meta = {"probe_set": "probe5", "seed": SEED, "n_union": int(len(pdat[1]["U"])),
                "n": {t: {s: int(len(v)) for s, v in d.items()} for t, d in pdat[0].items()}}
        (out_dir / "probe_design.json").write_text(json.dumps(meta, indent=1))
    else:
        smoke_ok = a.smoke and a.rec_set not in ("confirm5", "cross5") and a.don_set not in ("confirm5", "cross5")
        assert a.freeze or smoke_ok, "donor evaluation reads confirm5: only after freeze 2 (--freeze configs/pilot_v5/confirm.json)"
        fz = json.loads(Path(a.freeze).read_text()) if a.freeze else {}
        for s in (a.rec_set, a.don_set):
            p = ROOT / "cache" / "pilot_v5" / "data" / f"{s}.npz"
            want = fz.get("data_sha256", {}).get(s)
            assert want is None or sha256(p) == want, f"{s} changed after the freeze"
        rec_es, don_es = EvalSet(a.rec_set), EvalSet(a.don_set)
        dpath = out_dir / "donor_design.json"
        if dpath.exists():
            design, dmeta = json.loads(dpath.read_text())
        else:
            design, dmeta = donor_design(rec_es, don_es, n_rec=a.n_rec)
            dpath.write_text(json.dumps([design, dmeta]))
        print(f"donor design: {len(design)} receivers", flush=True)
    for spec in a.models.split(","):
        name, ckpt = spec.split("=")
        if a.skip_done and (out_dir / f"{name}_{a.what}.json").exists():
            print(name, "done, skipped", flush=True)
            continue
        if a.freeze:
            h = sha256(ckpt)
            assert frozen.get(str(Path(ckpt).resolve())) == h, f"{name}: checkpoint not frozen or hash mismatch"
        m = load(ckpt)
        t0 = time.time()
        if a.what == "probe":
            res = run_probe(m, name, es, pdat, sense, out_dir)
            res.update({"name": name, "ckpt": ckpt, "kind": m.arch.kind})
            (out_dir / f"{name}_probe.json").write_text(json.dumps(res, indent=1, default=float))
            msg = {k: round(v["micro"], 3) for k, v in res["tasks"]["P1_cur"]["fits"].items() if k.startswith("x2|")}
        else:
            arr, summ, gnames = run_donor(m, name, rec_es, don_es, design)
            np.savez_compressed(out_dir / f"{name}_donor.npz", **arr)
            (out_dir / f"{name}_donor.json").write_text(json.dumps({"name": name, "ckpt": ckpt, "groups": gnames,
                                                                    "mean": summ, "elapsed_s": time.time() - t0},
                                                                   indent=1))
            msg = {k: round(v, 4) for k, v in summ.items() if k.endswith("dnll_pos")}
        print(name, f"{time.time() - t0:.0f}s", json.dumps(msg), flush=True)
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
