"""Stage 3 F6 (GPU): learned orthogonal projector for the shared true dynamic bottleneck (boundaries 1, 2).

Frozen Ouro; only W is trained, U = QR(W) (exactly orthonormal). Objective: mean token KL(p_full ‖ p_bottleneck) on
calibration set A (wt_calib). Early stopping on the disjoint early-stop set E (wt_early). The development set B and
the confirmation set C are never used here.

  scripts/slurm/submit.sh --name stage3-learn --time 00:45:00 -- scripts/stage3_learn.py --runs 64:cpca,128:cpca,64:rand,128:rand
Writes cache/pilot_v1/bases/learned_r{r}_{init}.pt and results/pilot_v1/explore/stage3/learned_r{r}_{init}.json.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank import linalg as LA  # noqa: E402
from looprank.bases import BasisBank, random_basis  # noqa: E402
from looprank.common import CACHE, DATA, RES, job_info, seed_for, write_json  # noqa: E402
from looprank.data import SeqSet, batches  # noqa: E402
from looprank.functional import LearnedProjector, bottleneck_policy_from, kl_loss_for_policy  # noqa: E402
from looprank.loops import OuroLoop, natural_trajectory, run_policy  # noqa: E402
from looprank.metrics import ref_stats, shift_labels, token_metrics  # noqa: E402
from looprank.model_io import load_model, param_fingerprint  # noqa: E402

BOUNDARIES = (1, 2)


def prep(lm, ids, am):
    ctx = lm.prepare(ids, am)
    ctx["valid"] = ctx["attention_mask"].bool()
    labels, valid = shift_labels(ids.to(lm.device), am.to(lm.device))
    with torch.no_grad():
        traj = natural_trajectory(lm, ctx)
        lpf = torch.log_softmax(lm.readout(traj[lm.T]).float(), -1)
    return ctx, traj, lpf, labels, valid


@torch.no_grad()
def evaluate(lm, U, ss, bs=16):
    s = {"kl": 0.0, "nll": 0.0, "nll_full": 0.0, "n": 0.0}
    pol = bottleneck_policy_from(U, BOUNDARIES)
    for idx, ids, am in batches(ss, bs):
        ctx, traj, lpf, labels, valid = prep(lm, ids, am)
        h, _ = run_policy(lm, ctx, traj, pol)
        tm = token_metrics(lm.readout(h), labels, valid, {"logp": lpf, **{k: v for k, v in ref_stats(lpf).items() if k != "logp"}})
        s["kl"] += float(tm["kl"].sum())
        s["nll"] += float(tm["nll"].sum())
        s["nll_full"] += float((-lpf.gather(-1, labels.unsqueeze(-1)).squeeze(-1) * valid).sum())
        s["n"] += float(valid.sum())
    return {k: s[k] / s["n"] for k in ("kl", "nll", "nll_full")}


def train(lm, U0, train_ss, early_ss, lr, steps, bs, eval_every, patience, seed, log=None):
    proj = LearnedProjector(U0).cuda()
    opt = torch.optim.Adam(proj.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * min(s, steps) / steps)))
    rng = np.random.default_rng(seed)
    curve = []
    best = {"kl": float("inf"), "U": proj.U().detach().clone(), "step": 0}
    ev0 = evaluate(lm, proj.U().detach(), early_ss)
    curve.append({"step": 0, "train_kl": None, "early_kl": ev0["kl"], "early_nll": ev0["nll"], "orth_err": LA.orth_error(proj.U().detach().cpu())})
    best.update(kl=ev0["kl"])
    order = []
    step, bad = 0, 0
    t0 = time.time()
    run_kl = []
    while step < steps:
        if not order:
            order = list(rng.permutation(len(train_ss.lengths)))
        sel = np.array(sorted(order[:bs]))
        order = order[bs:]
        L = int(train_ss.lengths[sel].max())
        ids = torch.as_tensor(train_ss.ids[sel, :L].astype(np.int64))
        am = (torch.arange(L).unsqueeze(0) < torch.as_tensor(train_ss.lengths[sel]).unsqueeze(1)).long()
        ctx, traj, lpf, labels, valid = prep(lm, ids, am)
        U = proj.U()
        loss = kl_loss_for_policy(lm, ctx, traj, bottleneck_policy_from(U, BOUNDARIES), lpf, valid)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(proj.W.grad.norm())
        opt.step()
        sched.step()
        step += 1
        run_kl.append(float(loss))
        if step % eval_every == 0 or step == steps:
            Ud = proj.U().detach()
            ev = evaluate(lm, Ud, early_ss)
            rec = {"step": step, "train_kl": float(np.mean(run_kl)), "early_kl": ev["kl"], "early_nll": ev["nll"],
                   "orth_err": LA.orth_error(Ud.cpu()), "grad_norm": gn, "lr": sched.get_last_lr()[0], "t": time.time() - t0}
            curve.append(rec)
            run_kl = []
            if log:
                print(log, rec, flush=True)
            if ev["kl"] < best["kl"] - 1e-5:
                best = {"kl": ev["kl"], "U": Ud.clone(), "step": step}
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
    return best, curve, ev0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="64:cpca,128:cpca,64:rand,128:rand")
    ap.add_argument("--lrs", default="3e-4,1e-3,3e-3")
    ap.add_argument("--probe-steps", type=int, default=50)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--suffix", default="", help="appended to output names, e.g. _x for the extended family")
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B")
    ap.add_argument("--train-set", default="wt_calib", help="training split (wt_calib_big for the data-scaling check)")
    ap.add_argument("--prefix", default="", help="e.g. ouro26_ for Stage 6 (calibration moments and output names)")
    a = ap.parse_args()
    t0 = time.time()
    model = load_model(a.model)
    fp0 = param_fingerprint(model)
    lm = OuroLoop(model)
    bank = BasisBank(f"{a.prefix}wt_calib")
    train_ss = SeqSet.load(DATA / f"{a.train_set}.npz")
    early_ss = SeqSet.load(DATA / "wt_early.npz")
    out = RES / "explore" / "stage3" if not a.prefix else RES / "stage6" / a.prefix.rstrip("_")
    out.mkdir(parents=True, exist_ok=True)
    (CACHE / "bases").mkdir(parents=True, exist_ok=True)
    summary = {}
    for run in a.runs.split(","):
        r, init = run.split(":")
        r = int(r)
        U0 = bank.top("cpool23", r).clone() if init == "cpca" else random_basis(0, r).clone()
        seed = seed_for("learn", r, init)
        probes = {}
        for lr in [float(x) for x in a.lrs.split(",")]:
            best, curve, ev0 = train(lm, U0, train_ss, early_ss, lr, a.probe_steps, a.bs, a.probe_steps, 99, seed)
            probes[lr] = {"early_kl_end": curve[-1]["early_kl"], "early_kl_init": ev0["kl"]}
            print(f"probe r{r} {init} lr {lr}: {probes[lr]}", flush=True)
        lr_best = min(probes, key=lambda x: probes[x]["early_kl_end"])
        best, curve, ev0 = train(lm, U0, train_ss, early_ss, lr_best, a.steps, a.bs, a.eval_every, a.patience, seed,
                                 log=f"r{r}-{init}")
        name = f"{a.prefix}learned_r{r}_{init}{a.suffix}"
        torch.save({"U": best["U"].cpu(), "rank": r, "init": init, "lr": lr_best, "best_step": best["step"]},
                   CACHE / "bases" / f"{name}.pt")
        rec = {"rank": r, "init": init, "lr_probe": probes, "lr": lr_best, "best_step": best["step"], "best_early_kl": best["kl"],
               "init_early_kl": ev0["kl"], "init_early_nll": ev0["nll"], "full_early_nll": ev0["nll_full"],
               "orth_err_final": LA.orth_error(best["U"].cpu()), "curve": curve,
               "overlap_with_init": LA.subspace_overlap(best["U"].cpu(), U0.cpu()), "n_params": 2048 * r,
               "settings": {"train_set": a.train_set, "steps": a.steps, "lrs": a.lrs, "patience": a.patience, "bs": a.bs, "eval_every": a.eval_every}}
        write_json(out / f"{name}.json", rec)
        summary[name] = {k: rec[k] for k in ("lr", "best_step", "best_early_kl", "init_early_kl", "overlap_with_init", "orth_err_final")}
        print(name, summary[name], flush=True)
    write_json(out / f"learned_summary_{a.runs.replace(':', '-').replace(',', '_')}{a.suffix}.json",
               {"summary": summary, "frozen_backbone_ok": fp0 == param_fingerprint(model), "elapsed_s": time.time() - t0})
    job_info({"script": "stage3_learn", "runs": a.runs})


if __name__ == "__main__":
    main()
