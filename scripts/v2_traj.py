"""Pilot v2 Stage 9 paired-trajectory diagnostics (GPU, dev2). Mechanism only: 'inject2' (teacher-forced boundary-2
error computed on the natural trajectory) is an oracle diagnostic, never a deployable method.

  scripts/slurm/submit_v2.sh --name s9traj --time 00:20:00 -- scripts/v2_traj.py --set dev2 [--ifaces NAME,...]

For each condition: per-loop post-norm / pre-norm deviation from the natural trajectory (sums over valid tokens), and the
usual per-document NLL / KL sums (closed-loop and inject2 variants of every b1+b2 condition).
"""
import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank.bases import BasisBank, random_basis  # noqa: E402
from looprank.common import CACHE, CACHE2, DATA, RES2, git_commit, job_info, seed_for, write_json  # noqa: E402
from looprank.data import SeqSet, batches  # noqa: E402
from looprank.geometry import MatchedTransition  # noqa: E402
from looprank.interfaces import IfaceTransition, load_interface  # noqa: E402
from looprank.loops import OuroLoop, Policy, Transition  # noqa: E402
from looprank.metrics import DocAccumulator, ref_stats, shift_labels, token_metrics  # noqa: E402
from looprank.model_io import load_model, param_fingerprint  # noqa: E402
from looprank.traj import natural_with_pre, trace  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="dev2")
    ap.add_argument("--ifaces", default="")
    ap.add_argument("--tag", default="traj")
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    assert a.set not in ("confirm2", "cross2")
    t0 = time.time()
    model = load_model("ByteDance/Ouro-1.4B")
    fp0 = param_fingerprint(model)
    lm = OuroLoop(model)
    bank = BasisBank("wt_calib")
    U1 = torch.load(CACHE / "bases" / "learned_r128_cpca_big.pt", weights_only=False)["U"].float().cuda()
    meth = {"zero": lambda k: Transition("zero"),
            "scal0.5": lambda k: Transition("scal_fix", alpha=0.5),
            "pca_r128": lambda k: Transition("bottleneck", U=bank.top("cpool23", 128)),
            "pca_r512": lambda k: Transition("bottleneck", U=bank.top("cpool23", 512)),
            "rand_r128_s0": lambda k: Transition("bottleneck", U=random_basis(0, 128)),
            "v1_r128_cpca_big": lambda k: Transition("bottleneck", U=U1)}
    for n in [x for x in a.ifaces.split(",") if x]:
        it = load_interface(CACHE2 / "ifaces" / f"{n}.pt", which="best_kl")[0].eval()
        meth[n] = lambda k, it=it: IfaceTransition(it, k)
    ss = SeqSet.load(DATA / f"{a.set}.npz")
    acc = DocAccumulator()
    tr_sums = defaultdict(lambda: defaultdict(float))
    for bi, (idx, ids, am) in enumerate(batches(ss, a.bs)):
        with torch.no_grad():
            ctx = lm.prepare(ids, am)
            ctx["valid"] = ctx["attention_mask"].bool()
            labels, valid = shift_labels(ids.to(lm.device), am.to(lm.device))
            post, pre = natural_with_pre(lm, ctx)
            ref = ref_stats(lm.readout(post[lm.T]))
            conds = []
            for nm, mk in meth.items():
                for p, ks in (("b1", (1,)), ("b2", (2,)), ("b12", (1, 2))):
                    conds.append((f"TRJ|{nm}|{p}|closed", Policy(nm, {k: mk(k) for k in ks}), "closed"))
                conds.append((f"TRJ|{nm}|b12|inject2", Policy(nm, {k: mk(k) for k in (1, 2)}), "inject2"))
                if nm not in ("zero", "scal0.5"):
                    for mode in ("GM", "NM"):
                        sd = seed_for("geo", (mode, nm), int(idx[0]))
                        conds.append((f"TRJ|{mode}({nm})|b1|closed",
                                      Policy(nm, {1: MatchedTransition(mode, inner=mk(1), seed=sd)}), "closed"))
            nreal = float(ctx["valid"].sum())
            for name, pol, mode in conds:
                h, st = trace(lm, ctx, post, pre, pol, mode=mode)
                tm = token_metrics(lm.readout(h), labels, valid, ref)
                acc.add(name, ss.doc[idx], tm, valid)
                d = tr_sums[name]
                d["n_real"] += nreal
                for k, v in st.items():
                    d[k] += v
            # natural scale references: ‖h_t‖ and ‖h_t − h_{t-1}‖
            w = ctx["valid"].float()
            d = tr_sums["NAT"]
            d["n_real"] += nreal
            for t in range(1, 5):
                d[f"norm_h{t}"] += float((post[t].float().norm(dim=-1) * w).sum())
                d[f"norm_pre{t}"] += float((pre[t].float().norm(dim=-1) * w).sum())
                if t >= 2:
                    d[f"norm_d{t - 1}"] += float(((post[t].float() - post[t - 1].float()).norm(dim=-1) * w).sum())
            print(f"batch {bi} {time.time() - t0:.0f}s", flush=True)
            del post, pre, ref
    out = RES2 / "explore" / f"traj_{a.set}_{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    acc.to_frame().to_parquet(out / "per_doc.parquet")
    pd.DataFrame({k: dict(v) for k, v in tr_sums.items()}).T.to_parquet(out / "traj_sums.parquet")
    fp1 = param_fingerprint(model)
    write_json(out / "meta.json", {"set": a.set, "methods": list(meth), "git": git_commit(), "frozen_backbone_ok": fp0 == fp1,
                                   "elapsed_s": time.time() - t0})
    job_info({"script": "v2_traj"})
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
