"""Development sweeps for Stage 2 (update projection) and Stage 4 (true dynamic bottleneck), plus functional /
learned bases when their basis files exist. Closed-loop everywhere; open-loop variants are labelled 'OL'.

  scripts/slurm/submit.sh --name sweep-dev --time 00:40:00 -- scripts/sweep.py --set wt_dev --families s2,s4
Config names: FAMILY|method|position|r<rank>|s<seed>.
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank.bases import GRAD_POOLS, BasisBank, random_basis  # noqa: E402
from looprank.common import CACHE, DATA, RES, git_commit, job_info, seed_for, write_json  # noqa: E402
from looprank.data import SeqSet  # noqa: E402
from looprank.engine import evaluate, rows_perm  # noqa: E402
from looprank.loops import OuroLoop, Policy, Transition  # noqa: E402
from looprank.model_io import load_model, param_fingerprint  # noqa: E402

POS = {"b1": (1,), "b2": (2,), "b3": (3,), "b12": (1, 2), "b123": (1, 2, 3)}
RANKS = [8, 16, 32, 64, 128, 256, 512, 1024]
D = 2048


def base_policies():
    return [Policy("BASE|full"), Policy("BASE|static", static_only=True), Policy("BASE|readout1", readout_at=1),
            Policy("BASE|readout3", readout_at=3)]


def s2_policies(bank, ranks, positions, methods, seeds=(0, 1, 2)):
    """Stage 2: y' = x + P(y − x) (and variants) at the given boundaries."""
    out = []
    for pos in positions:
        ks = POS[pos]
        out.append(Policy(f"S2|zero|{pos}|r0", {k: Transition("zero") for k in ks}))
        out.append(Policy(f"S2|mean|{pos}|r0", {k: Transition("mean", mu=bank.mean(f"d{k}")) for k in ks}))
        out.append(Policy(f"S2|identity|{pos}|r{D}", {k: Transition("identity") for k in ks}))
        out.append(Policy(f"S2|dpca|{pos}|r{D}", {k: Transition("proj", U=bank.top(f"d{k}", D)) for k in ks}))
        for r in ranks:
            for m in methods:
                if m == "rand":
                    for s in seeds:
                        out.append(Policy(f"S2|rand|{pos}|r{r}|s{s}", {k: Transition("proj", U=random_basis(s, r)) for k in ks}))
                    continue
                tr = {}
                for k in ks:
                    if m == "dpca":
                        tr[k] = Transition("proj", U=bank.top(f"d{k}", r))
                    elif m == "hpca":
                        tr[k] = Transition("proj", U=bank.top(f"h{k + 1}", r))
                    elif m == "bottom":
                        tr[k] = Transition("proj", U=bank.bottom(f"d{k}", r))
                    elif m == "shared":
                        tr[k] = Transition("proj", U=bank.top("dpool123", r))
                    elif m == "affine":
                        tr[k] = Transition("affine", U=bank.top(f"d{k}", r, centered=True), mu=bank.mean(f"d{k}"))
                    elif m == "scal_cur":
                        tr[k] = Transition("scal_cur", U=bank.top(f"d{k}", r))
                    elif m == "scal_fix":
                        tr[k] = Transition("scal_fix", alpha=bank.alpha(f"d{k}", r))
                    elif m == "normrest":
                        tr[k] = Transition("normrest", U=bank.top(f"d{k}", r))
                    elif m == "OL_dpca":
                        tr[k] = Transition("openloop_proj", U=bank.top(f"d{k}", r))
                    else:
                        raise ValueError(m)
                out.append(Policy(f"S2|{m}|{pos}|r{r}", tr))
    return out


def s4_policies(bank, ranks, methods, seeds=(0, 1, 2), extra_bases=None):
    """Stage 4: x = a + U Uᵀ(y − a) at boundaries 1, 2 (final loop read out in full unless 'bn_all')."""
    out = [Policy("S4|static|b12|r0", {k: Transition("bottleneck", U=bank.top("cpool23", 0)) for k in (1, 2)})]
    for r in ranks:
        for m in methods:
            if m == "bn_rand":
                for s in seeds:
                    out.append(Policy(f"S4|bn_rand|b12|r{r}|s{s}", {k: Transition("bottleneck", U=random_basis(s, r)) for k in (1, 2)}))
                continue
            if m == "bn_cpca":
                tr = {k: Transition("bottleneck", U=bank.top("cpool23", r)) for k in (1, 2)}
            elif m == "bn_dpca":
                tr = {k: Transition("bottleneck", U=bank.top("dpool12", r)) for k in (1, 2)}
            elif m == "bn_hpca":
                tr = {k: Transition("bottleneck", U=bank.top("hpool23", r)) for k in (1, 2)}
            elif m == "bn_cpca_ls":
                tr = {1: Transition("bottleneck", U=bank.top("c2", r)), 2: Transition("bottleneck", U=bank.top("c3", r))}
            elif m == "noanchor":
                tr = {k: Transition("noanchor", U=bank.top("hpool23", r)) for k in (1, 2)}
            elif m == "meananchor":
                tr = {k: Transition("anchor_const", U=bank.top("hpool23", r, centered=True), mu=bank.mean("hpool23"))
                      for k in (1, 2)}
            elif m == "embanchor":
                tr = {k: Transition("anchor_emb", U=bank.top("epool23", r)) for k in (1, 2)}
            elif m == "bn_all":
                tr = {k: Transition("bottleneck", U=bank.top("cpool234", r)) for k in (1, 2, 3)}
            elif m == "shuffle":
                tr = None   # built per batch
            elif extra_bases and m in extra_bases:
                Ub = extra_bases[m]
                fixed_r = EXTRA_RANK.get(m)
                if fixed_r is not None and fixed_r != r:
                    continue   # learned bases are not nested: evaluate only at their own rank
                if isinstance(Ub, dict):
                    tr = {k: Transition("bottleneck", U=Ub[k][:, :r]) for k in (1, 2)}
                else:
                    tr = {k: Transition("bottleneck", U=Ub[:, :r]) for k in (1, 2)}
            else:
                raise ValueError(m)
            pos = "b123" if m == "bn_all" else "b12"
            out.append(Policy(f"S4|{m}|{pos}|r{r}", tr if tr is not None else {}))
    return out


S2_FUNC = {"g_clean": "g_k{k}_t1.0", "g_mid": "g_k{k}_t0.5", "g_start": "g_k{k}_t0.0", "g_multi": "gmulti_k{k}",
           "fisher": "f_k{k}", "ng_clean": "ng_k{k}_t1.0", "ng_mid": "ng_k{k}_t0.5", "nfisher": "nf_k{k}"}
S4_FUNC = {"bn_gclean": "gclean12", "bn_gmid": "gmid12", "bn_gstart": "gstart12", "bn_gmulti": "gmulti12",
           "bn_fisher": "fisher12", "bn_ngclean": "ngclean12", "bn_ngmid": "ngmid12", "bn_nfisher": "nfisher12"}


def functional_policies(gbank, ranks, positions, s2_methods, s4_methods):
    """Stage 3 bases used inside Stage 2 (loop-specific, per boundary) and Stage 4 (shared, pooled over b1, b2)."""
    out = []
    for r in ranks:
        for pos in positions:
            for m in s2_methods:
                out.append(Policy(f"S2|{m}|{pos}|r{r}", {k: Transition("proj", U=gbank.top(S2_FUNC[m].format(k=k), r))
                                                         for k in POS[pos]}))
        for m in s4_methods:
            out.append(Policy(f"S4|{m}|b12|r{r}", {k: Transition("bottleneck", U=gbank.top(S4_FUNC[m], r)) for k in (1, 2)}))
    return out


EXTRA_RANK = {}


def load_extra_bases(names):
    out = {}
    for n in names:
        p = CACHE / "bases" / f"{n}.pt"
        if p.exists():
            obj = torch.load(p, weights_only=False)
            U = obj["U"]
            if "rank" in obj:
                EXTRA_RANK[n] = int(obj["rank"])
            out[n] = {k: v.float().cuda() for k, v in U.items()} if isinstance(U, dict) else U.float().cuda()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="wt_dev")
    ap.add_argument("--families", default="s2,s4")
    ap.add_argument("--s2-methods", default="dpca,hpca,bottom,shared,affine,scal_cur,scal_fix,normrest,rand,OL_dpca")
    ap.add_argument("--s2-positions", default="b1,b2,b3,b12,b123")
    ap.add_argument("--s4-methods", default="bn_rand,bn_cpca,bn_dpca,bn_hpca,bn_cpca_ls,noanchor,meananchor,embanchor,shuffle,bn_all")
    ap.add_argument("--ranks", default=",".join(map(str, RANKS + [D])))
    ap.add_argument("--extra", default="", help="functional / learned basis files in cache/pilot_v1/bases (S4 methods)")
    ap.add_argument("--calib", default="wt_calib")
    ap.add_argument("--gbank", default="", help="gradient-moment file (e.g. grads_wt_calib) -> functional families")
    ap.add_argument("--f-positions", default="b1,b2,b3,b12")
    ap.add_argument("--f-s2-methods", default=",".join(S2_FUNC))
    ap.add_argument("--f-s4-methods", default=",".join(S4_FUNC))
    ap.add_argument("--tag", default="")
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B")
    ap.add_argument("--outdir", default="", help="override the output directory (Stage 6)")
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    t0 = time.time()
    ranks = [int(x) for x in a.ranks.split(",") if x]
    out = RES / "explore" / f"sweep_{a.set}{('_' + a.tag) if a.tag else ''}"
    if a.outdir:
        out = RES / a.outdir
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(a.model)
    fp0 = param_fingerprint(model)
    lm = OuroLoop(model)
    bank = BasisBank(a.calib)
    extra = load_extra_bases([x for x in a.extra.split(",") if x])
    fams = a.families.split(",")
    static = base_policies()
    if "s2" in fams:
        static += s2_policies(bank, [r for r in ranks if r < D], a.s2_positions.split(","), a.s2_methods.split(","))
    s4m = [m for m in a.s4_methods.split(",") if m and m != "none"] + list(extra)
    if "s4" in fams:
        static += s4_policies(bank, ranks, [m for m in s4m if m], extra_bases=extra)
    if a.gbank:
        gbank = BasisBank(a.gbank, pools=GRAD_POOLS)
        static += functional_policies(gbank, [r for r in ranks if r < D], a.f_positions.split(","),
                                      [m for m in a.f_s2_methods.split(",") if m], [m for m in a.f_s4_methods.split(",") if m])
    shuffle_ranks = [r for r in ranks] if ("s4" in fams and "shuffle" in s4m) else []
    static = [p for p in static if not p.name.startswith("S4|shuffle")]

    def pols(idx, B):
        ps = list(static)
        perm = rows_perm(B, seed_for("shuffle", int(idx[0]), B))
        for r in shuffle_ranks:
            ps.append(Policy(f"S4|shuffle|b12|r{r}", {k: Transition("bn_shuffle", U=bank.top("cpool23", r), perm=perm)
                                                    for k in (1, 2)}))
        return ps

    print(f"{len(static) + len(shuffle_ranks)} policies on {a.set}", flush=True)
    ss = SeqSet.load(DATA / f"{a.set}.npz")
    df, dg = evaluate(lm, ss, pols, batch_size=a.bs, track=True, log_every=1, tag=a.set)
    df.to_parquet(out / "per_doc.parquet")
    dg.to_parquet(out / "diag.parquet")
    fp1 = param_fingerprint(model)
    write_json(out / "meta.json", {"model": a.model, "set": a.set, "calib": a.calib, "families": fams, "ranks": ranks, "n_policies": int(df.cfg.nunique()),
                                   "extra_bases": list(extra), "git": git_commit(), "frozen_backbone_ok": fp0 == fp1,
                                   "elapsed_s": time.time() - t0})
    job_info({"script": "sweep", "set": a.set, "tag": a.tag})
    print("done", time.time() - t0, "frozen ok", fp0 == fp1)


if __name__ == "__main__":
    main()
