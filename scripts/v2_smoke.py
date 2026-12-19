"""Pilot v2 smoke test + throughput benchmark (GPU, B200).

  scripts/slurm/submit_v2.sh --name smoke --time 00:20:00 -- scripts/v2_smoke.py

1. backbone fingerprint equals the v1 one (same weights on the new hardware);
2. forward throughput (bs 8/16/32) and multi-run training step cost / peak memory (1, 2, 4, 6 runs; group sizes);
3. bf16 equivalences: M1 interface vs v1 bottleneck Transition (same U); M3/M2 PCA init vs M1 PCA init;
   grouped vs ungrouped training forward; zero(b1) vs full3 bit-identity;
4. v1 learned r128_big on the historical wt_dev set, to compare with the v1 (B300) number.
Training-stream batches come from train2; es2 is used only for timing the early-stop evaluation. No checkpoint is kept.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank.bases import BasisBank  # noqa: E402
from looprank.common import CACHE, DATA, RES2, job_info, write_json  # noqa: E402
from looprank.data import SeqSet, batches  # noqa: E402
from looprank.engine import evaluate as eng_eval  # noqa: E402
from looprank.interfaces import IfaceSpec, IfaceTransition, build_interface  # noqa: E402
from looprank.loops import OuroLoop, Policy, Transition, natural_trajectory, run_policy  # noqa: E402
from looprank.metrics import summarize  # noqa: E402
from looprank.model_io import load_model, param_fingerprint  # noqa: E402
from looprank.trainer import Run, Stream, grouped_forward, train  # noqa: E402

V1_FP = "6845136ef2f584ea"


def sync():
    torch.cuda.synchronize()


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="writes smoke_<tag>.json (e.g. another GPU type)")
    ap.add_argument("--quick", action="store_true", help="throughput + equivalences only (no wt_dev evaluation)")
    a = ap.parse_args()
    out = {}
    t00 = time.time()
    model = load_model("ByteDance/Ouro-1.4B")
    fp = param_fingerprint(model)
    out["fingerprint"] = fp
    out["fingerprint_matches_v1_prefix"] = fp.startswith(V1_FP)
    out["gpu"] = torch.cuda.get_device_name(0)
    lm = OuroLoop(model)
    tr2 = SeqSet.load(DATA / "train2.npz")
    es = SeqSet.load(DATA / "es2.npz")
    bank = BasisBank("wt_calib")
    U_pca = bank.top("cpool23", 512)
    # ---------------------------------------------------------------- forward throughput
    thr = {}
    with torch.no_grad():
        for bs in (8, 16, 32):
            ids = torch.as_tensor(tr2.ids[:bs].astype(np.int64))
            am = torch.ones_like(ids)
            ctx = lm.prepare(ids, am)
            natural_trajectory(lm, ctx)
            sync()
            t = time.time()
            for _ in range(3):
                natural_trajectory(lm, ctx)
            sync()
            dt = (time.time() - t) / 3
            thr[bs] = {"full4_s": dt, "tok_per_s": bs * 512 / dt, "loop_s": dt / 4}
    out["forward"] = thr
    print("forward", thr, flush=True)
    # ---------------------------------------------------------------- bf16 equivalences
    eq = {}
    U1 = torch.load(CACHE / "bases" / "learned_r128_cpca_big.pt", weights_only=False)["U"].float().cuda()
    ids = torch.as_tensor(es.ids[:16].astype(np.int64))
    am = torch.ones_like(ids)
    with torch.no_grad():
        ctx = lm.prepare(ids, am)
        ctx["valid"] = am.cuda().bool()
        traj = natural_trajectory(lm, ctx)
        f = lambda p: lm.readout(run_policy(lm, ctx, traj, p)[0]).float()  # noqa: E731
        m1 = build_interface(IfaceSpec("M1", 128), "m1", U_m1=U1)
        a = f(Policy("m1", {k: IfaceTransition(m1, k) for k in (1, 2)}))
        b = f(Policy("v1", {k: Transition("bottleneck", U=U1) for k in (1, 2)}))
        eq["M1iface_vs_v1_transition_logit_maxabs"] = float((a - b).abs().max())
        eq["M1iface_vs_v1_transition_rel_l2"] = float((a - b).norm() / b.norm())
        outs = {}
        for fam in ("M1", "M2g", "M2d", "M3a", "M3"):
            it = build_interface(IfaceSpec(fam, 128), "pca", U_pca=U_pca)
            outs[fam] = f(Policy(fam, {k: IfaceTransition(it, k) for k in (1, 2)}))
        for fam in outs:
            eq[f"{fam}_pca_init_vs_M1_maxabs"] = float((outs[fam] - outs["M1"]).abs().max())
        z = f(Policy("z", {1: Transition("zero")}))
        r3 = f(Policy("r3", readout_at=3))
        eq["zero_b1_vs_full3_maxabs"] = float((z - r3).abs().max())
        z2 = f(Policy("z", {2: Transition("zero")}))
        eq["zero_b2_vs_full3_maxabs"] = float((z2 - r3).abs().max())
        # grouped vs separate forward (bf16 batch-composition noise)
        its = [build_interface(IfaceSpec("M1", 128), "m1", U_m1=U1) for _ in range(4)]
        runs = [Run(f"g{i}", it, "A", 1) for i, it in enumerate(its)]
        lp4, _ = grouped_forward(lm, runs, [(traj[1], traj[2])] * 4, lm.prepare(torch.cat([ids] * 4), torch.cat([am] * 4)))
        lp1, _ = grouped_forward(lm, runs[:1], [(traj[1], traj[2])], ctx)
        eq["grouped4_vs_single_logp_maxabs"] = float((lp4[:16] - lp1).abs().max())
        eq["grouped4_rows_identical_across_runs"] = float((lp4[:16] - lp4[16:32]).abs().max())
        lpf = torch.log_softmax(lm.readout(traj[4]).float(), -1)
        kl_g = float((lpf.exp() * (lpf - lp4[:16])).sum(-1).mean())
        kl_s = float((lpf.exp() * (lpf - lp1)).sum(-1).mean())
        eq["grouped_vs_single_KL"] = [kl_g, kl_s]
        del traj
    out["equivalence"] = eq
    print("equivalence", eq, flush=True)
    # ---------------------------------------------------------------- training step cost
    bench = {}
    for K, group in (((1, 1), (4, 2), (6, 3)) if a.quick else ((1, 1), (2, 2), (4, 4), (4, 2), (6, 6), (6, 3))):
        torch.cuda.reset_peak_memory_stats()
        fams = ["M1", "M3", "M2d", "M3a", "M2g", "M1"][:K]
        runs = [Run(f"b{K}_{i}", build_interface(IfaceSpec(f, 128), "pca", U_pca=U_pca), "A", 12) for i, f in enumerate(fams)]
        streams = {"A": Stream("A", tr2, 99, 8)}
        tiny_es = SeqSet("es_tiny", es.ids[:8], es.lengths[:8], es.doc[:8], es.chunk[:8])
        sync()
        t = time.time()
        recs, job, _ = train(lm, streams, runs, tiny_es, eval_every=1000, patience=99, group=group, log=lambda *a: None)
        sync()
        dt = time.time() - t
        bench[f"K{K}_G{group}"] = {"s_per_step": dt / 12, "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30,
                                   "s_per_run_step": dt / 12 / K}
        print("bench", K, group, bench[f"K{K}_G{group}"], flush=True)
    out["train_bench_12steps_incl_2_tiny_evals"] = bench
    # es2 evaluation cost for 4 runs
    runs = [Run(f"e{i}", build_interface(IfaceSpec("M1", 128), "pca", U_pca=U_pca), "A", 1) for i in range(4)]
    from looprank.trainer import evaluate as tr_eval
    sync()
    t = time.time()
    tr_eval(lm, runs, es, bs=16, group=4)
    sync()
    out["es2_eval_4runs_s"] = time.time() - t
    if a.quick:
        out["elapsed_s"] = time.time() - t00
        out["frozen_backbone_ok"] = param_fingerprint(model) == fp
        write_json(RES2 / "smoke" / f"smoke_{a.tag or 'quick'}.json", out)
        job_info({"script": "v2_smoke", "quick": True})
        print("done", out["elapsed_s"])
        return
    # ---------------------------------------------------------------- v1 learned on historical wt_dev
    wd = SeqSet.load(DATA / "wt_dev.npz")
    pols = [Policy("BASE|full4"), Policy("v1", {k: Transition("bottleneck", U=U1) for k in (1, 2)}),
            Policy("m1iface", {k: IfaceTransition(m1, k) for k in (1, 2)})]
    df, _ = eng_eval(lm, wd, lambda idx, B: pols, batch_size=32, track=False)
    sm = summarize(df)
    out["v1_learned_r128_big_wt_dev_dnll_B200"] = float(sm.loc["v1", "nll"] - sm.loc["BASE|full4", "nll"])
    out["m1iface_wt_dev_dnll_B200"] = float(sm.loc["m1iface", "nll"] - sm.loc["BASE|full4", "nll"])
    out["v1_learned_r128_big_wt_dev_dnll_B300_v1"] = 0.047468137896613
    out["full_wt_dev_nll_B200"] = float(sm.loc["BASE|full4", "nll"])
    out["full_wt_dev_nll_B300_v1"] = 1.9983
    out["frozen_backbone_ok"] = param_fingerprint(model) == fp
    out["elapsed_s"] = time.time() - t00
    write_json(RES2 / "smoke" / (f"smoke_{a.tag}.json" if a.tag else "smoke.json"), out)
    job_info({"script": "v2_smoke"})
    print("done", out["elapsed_s"])


if __name__ == "__main__":
    main()
