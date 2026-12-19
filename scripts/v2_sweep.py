"""Pilot v2 development sweeps (GPU) on dev2 (or a historical set): Stages 7, 8, 9 and trained-interface evaluation.

  scripts/slurm/submit_v2.sh --name s78 --time 00:40:00 -- scripts/v2_sweep.py --set dev2 --families s7,s8b1 --tag s78

Families (policy names FAMILY|method|position|r<rank>|variant):
  s7      BASE full1..full4, static; UPD zero at b1, b2, b12, b123; logit-identity checks written to identities.json
  s8b1    Stage 8 at b1: G0, G1, G2–G9 + G5r for 14 ranks × Haar seeds {0,1,2}; 2-D grid (α, β) × η seeds {0, 1}
  s8b2    Stage 8 at b2 (rank subset) + grid (one η seed)        s8b12   Stage 8 at b1 and b2 (rank subset)
  s8twin  geometric twins of Δ-PCA (d1) and v1 learned r128 at b1 (G2, G3, G4, G5, G5r, G7, G9)
  s9      Stage 9 methods at b1 / b2 / b12 + GM and NM matched controls + BETA calibration lines at b1, b2
  s9upd   v1's update-projection definition of the single-b2 condition (x3 = x + P(y3 − x)), its GM / NM controls,
          and the b1+b2 update-projection identity check (PILOT_V2_PLAN.md §13 A5; secondary analysis)
  s9cal   loss- and KL-matched BETA controls (needs --calib <dirs of previous s9 / s9upd sweeps, comma-separated>)
  if      trained interfaces (--ifaces names; KL- and NLL-selected checkpoints) at b12 (and b1/b2 with --if-single)
Noise draws: one generator seed per (batch, condition seed): seed_for('geo', seed, first doc index of the batch).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank.bases import BasisBank, random_basis  # noqa: E402
from looprank.common import sha256_file, CACHE, CACHE2, DATA, RES2, git_commit, job_info, seed_for, write_json  # noqa: E402
from looprank.data import SeqSet, batches  # noqa: E402
from looprank.engine import evaluate  # noqa: E402
from looprank.geometry import GeoTransition, MatchedTransition, identity_checks  # noqa: E402
from looprank.interfaces import IfaceTransition, load_interface  # noqa: E402
from looprank.loops import OuroLoop, Policy, Transition, natural_trajectory, run_policy  # noqa: E402
from looprank.model_io import load_model, param_fingerprint  # noqa: E402

D = 2048
RANKS8 = [0, 32, 64, 128, 256, 512, 768, 1024, 1280, 1536, 1792, 1920, 2016, 2048]
RANKS8_SUB = [32, 128, 512, 1024, 1536, 2016]
CONDS = ["G2", "G3", "G4", "G5", "G5r", "G6", "G7", "G8", "G9"]
ALPHAS = [0, 0.25, 0.5, 0.75, 1.0]
BETAS = [0, 0.1, 0.25, 0.5, 0.75, 1.0]
BETA_LINE = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
POS = {"b1": (1,), "b2": (2,), "b12": (1, 2)}
FORBIDDEN = {"confirm2", "cross2"}


def nseed(s, idx):
    return seed_for("geo", s, int(idx[0]))


def s7_policies():
    out = [Policy(f"BASE|full{t}", readout_at=t) for t in (1, 2, 3)] + [Policy("BASE|full4"),
                                                                       Policy("BASE|static", static_only=True)]
    for pos, ks in (("b1", (1,)), ("b2", (2,)), ("b12", (1, 2)), ("b123", (1, 2, 3))):
        out.append(Policy(f"UPD|zero|{pos}|r0", {k: Transition("zero") for k in ks}))
    return out


def s8_policies(idx, pos, ranks, seeds, conds, grid_seeds, extra_bases=None):
    ks = POS[pos]
    out = []
    if pos == "b1":
        out += [Policy("GEO|G0|b1", {1: GeoTransition("G0")}), Policy("GEO|G1|b1", {1: GeoTransition("G1")})]
    for r in ranks:
        for s in (seeds if 0 < r < D else seeds[:1]):
            U = random_basis(s, r) if r < D else random_basis(s, D)
            cs = conds if 0 < r < D else ["G2", "G3", "G4"]
            for c in cs:
                out.append(Policy(f"GEO|{c}|{pos}|r{r}|s{s}", {k: GeoTransition(c, U=U, seed=nseed((s, k, 'n'), idx))
                                                               for k in ks}))
    for e in grid_seeds:
        for al in ALPHAS:
            for be in BETAS:
                out.append(Policy(f"GEO|grid|{pos}|a{al}_b{be}|e{e}",
                                  {k: GeoTransition("grid", alpha=al, beta=be, seed=nseed(("grid", e, k), idx)) for k in ks}))
    for nm, (U, rr) in (extra_bases or {}).items():
        for c in ["G2", "G3", "G4", "G5", "G5r", "G7", "G9"]:
            out.append(Policy(f"GEO|{c}|{pos}|r{rr}|{nm}", {k: GeoTransition(c, U=U, seed=nseed((nm, k, 'n'), idx))
                                                            for k in ks}))
    return out


def s9_methods(bank, v1_learned, ifaces):
    """name -> (rank, {k: transition}) for single boundaries; bottleneck interfaces (anchor b = h1)."""
    m = {}
    for al in (0.25, 0.5, 0.75):
        m[f"scal{al}"] = (0, lambda k, al=al: Transition("scal_fix", alpha=al))
    for r in (128, 512):
        for s in (0, 1, 2):
            m[f"rand_r{r}_s{s}"] = (r, lambda k, r=r, s=s: Transition("bottleneck", U=random_basis(s, r)))
        m[f"pca_r{r}"] = (r, lambda k, r=r: Transition("bottleneck", U=bank.top("cpool23", r)))
    for nm, U in v1_learned.items():
        m[nm] = (U.shape[1], lambda k, U=U: Transition("bottleneck", U=U))
    for nm, iface in ifaces.items():
        m[nm] = (iface.spec.r, lambda k, iface=iface: IfaceTransition(iface, k))
    return m


def s9_policies(idx, methods, with_controls=True):
    out = [Policy(f"ACC|zero|{p}", {k: Transition("zero") for k in ks}) for p, ks in POS.items()]
    for nm, (r, mk) in methods.items():
        for p, ks in POS.items():
            out.append(Policy(f"ACC|{nm}|{p}", {k: mk(k) for k in ks}))
            if with_controls and not nm.startswith("scal"):
                for mode in ("GM", "NM"):
                    out.append(Policy(f"ACC|{mode}({nm})|{p}",
                                      {k: MatchedTransition(mode, inner=mk(k), seed=nseed((mode, nm, k), idx)) for k in ks}))
    if with_controls:
        for be in BETA_LINE:
            for p in ("b1", "b2"):
                out.append(Policy(f"ACC|beta{be}|{p}", {k: MatchedTransition("BETA", beta=be, seed=nseed(("beta", k), idx))
                                                       for k in POS[p]}))
    return out


def s9upd_policies(idx, methods):
    """Update-projection variants for methods with a fixed basis (bottleneck transitions with a .U)."""
    out = []
    for nm, (r, mk) in methods.items():
        t2 = mk(2)
        if nm.startswith("scal") or getattr(t2, "kind", None) != "bottleneck":
            continue
        U = t2.U
        out.append(Policy(f"ACC|{nm}|b2upd", {2: Transition("proj", U=U)}))
        out.append(Policy(f"ACC|{nm}|b12upd", {k: Transition("proj", U=U) for k in (1, 2)}))
        for mode in ("GM", "NM"):
            out.append(Policy(f"ACC|{mode}({nm})|b2upd",
                              {2: MatchedTransition(mode, inner=Transition("proj", U=U), seed=nseed((mode, nm, 2), idx))}))
    return out


def calib_betas(calib_dir, methods):
    """Monotone interpolation of the BETA lines (b1, b2) to match each method's single-boundary ΔNLL and KL.
    calib_dir may list several sweep directories (comma-separated); duplicated (cfg, doc) rows are counted once."""
    df = pd.concat([pd.read_parquet(Path(d) / "per_doc.parquet") for d in str(calib_dir).split(",") if d])
    df = df.drop_duplicates(["cfg", "doc"])
    g = df.groupby("cfg").sum(numeric_only=True)
    nll = g["nll"] / g["n_tok"]
    kl = g["kl"] / g["n_tok"]
    base = nll["BASE|full4"]          # every sweep includes BASE|full4
    out = {}
    for p in ("b1", "b2"):
        bs = np.array([0.0] + BETA_LINE)
        dn = np.array([0.0] + [nll[f"ACC|beta{b}|{p}"] - base for b in BETA_LINE])
        kk = np.array([0.0] + [kl[f"ACC|beta{b}|{p}"] for b in BETA_LINE])
        dn, kk = np.maximum.accumulate(dn), np.maximum.accumulate(kk)
        for nm in methods:
            if nm.startswith("scal"):
                continue
            tgt_n = nll[f"ACC|{nm}|{p}"] - base
            tgt_k = kl[f"ACC|{nm}|{p}"]
            out[(nm, p, "LM")] = float(np.interp(tgt_n, dn, bs)) if tgt_n <= dn[-1] else None
            out[(nm, p, "KM")] = float(np.interp(tgt_k, kk, bs)) if tgt_k <= kk[-1] else None
            if p == "b2" and f"ACC|{nm}|b2upd" in nll.index:     # update-projection single-b2 targets (A5)
                tn, tk = nll[f"ACC|{nm}|b2upd"] - base, kl[f"ACC|{nm}|b2upd"]
                out[(nm, "b2upd", "LM")] = float(np.interp(tn, dn, bs)) if tn <= dn[-1] else None
                out[(nm, "b2upd", "KM")] = float(np.interp(tk, kk, bs)) if tk <= kk[-1] else None
    return out


def s9cal_policies(idx, betas, methods):
    out = []
    for nm in methods:
        if nm.startswith("scal"):
            continue
        for crit in ("LM", "KM"):
            b1, b2 = betas.get((nm, "b1", crit)), betas.get((nm, "b2", crit))
            if b1 is None or b2 is None:
                continue
            pos = [("b1", {1: b1}), ("b2", {2: b2}), ("b12", {1: b1, 2: b2})]
            b2u = betas.get((nm, "b2upd", crit))
            if b2u is not None:
                pos += [("b2upd", {2: b2u}), ("b12upd", {1: b1, 2: b2u})]
            for p, bb in pos:
                out.append(Policy(f"ACC|{crit}({nm})|{p}", {k: MatchedTransition("BETA", beta=v, seed=nseed(("beta", k), idx))
                                                           for k, v in bb.items()}))
    return out


@torch.no_grad()
def s7_identities(lm, ss, n_batches=2, bs=32):
    """Logit-level identities in identical batches: zero(b1) vs full3, zero(b2) vs full3, zero(b12) vs full2 / static."""
    res = []
    for bi, (idx, ids, am) in enumerate(batches(ss, bs)):
        if bi >= n_batches:
            break
        ctx = lm.prepare(ids, am)
        ctx["valid"] = ctx["attention_mask"].bool()
        traj = natural_trajectory(lm, ctx)
        L = {p.name: lm.readout(run_policy(lm, ctx, traj, p)[0]).float() for p in s7_policies()}
        for a, b in (("UPD|zero|b1|r0", "BASE|full3"), ("UPD|zero|b2|r0", "BASE|full3"), ("UPD|zero|b12|r0", "BASE|full2"),
                     ("BASE|static", "BASE|full2"), ("UPD|zero|b123|r0", "BASE|full1")):
            res.append({"batch": bi, "a": a, "b": b, "logit_max_abs": float((L[a] - L[b]).abs().max())})
        # decomposition identities on real states (b1: x = h1, y = h2)
        if bi == 0:
            for r in (32, 512, 1024, 2016):
                ic = identity_checks(traj[1].float(), traj[2].float(), random_basis(0, r), ctx["valid"])
                res.append({"batch": bi, "identity_rank": r, "d": D, "r_over_d": r / D,
                            "beta_var_theory": (r / D) * (1 - r / D) * 2 / (D + 2), **{f"{k}_{kk}": vv for k, v in ic.items() for kk, vv in v.items()}})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="dev2")
    ap.add_argument("--families", default="s7")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ifaces", default="", help="v2 run names (cache/pilot_v2/ifaces/<name>.pt)")
    ap.add_argument("--if-which", default="best_kl,best_nll")
    ap.add_argument("--if-single", action="store_true", help="also evaluate interfaces at b1 and b2 alone")
    ap.add_argument("--v1-learned", default="learned_r128_cpca_big")
    ap.add_argument("--s9-ifaces", default="", help="v2 run names added as Stage 9 methods (KL-selected checkpoint)")
    ap.add_argument("--s9-only-ifaces", action="store_true", help="Stage 9 methods = only the --s9-ifaces interfaces")
    ap.add_argument("--calib", default="", help="directory of the s9 sweep used to calibrate LM / KM controls")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--confirm", action="store_true", help="Stage 7/9 recheck on confirm2 after the freeze (runs once)")
    a = ap.parse_args()
    frozen = None
    if a.confirm:      # pre-registered Stage 7/9 recheck on a confirmation set (PILOT_V2_PLAN.md §11 D), runs once
        from looprank.common import ROOT
        from looprank.freeze import verify_frozen

        frozen = verify_frozen(ROOT / "configs" / "pilot_v2_confirm.json")
        assert set(a.families.split(",")) <= {"s7", "s9", "s9upd", "s9cal"}, "confirm mode: Stage 7/9 families only"
        assert all("/explore/sweep_dev2_" in d for d in a.calib.split(",") if d), "LM/KM controls are calibrated on dev2"
        fz_if = frozen["config"]["ifaces"]
        for n in [x for x in a.s9_ifaces.split(",") if x]:     # v2 interfaces must be frozen checkpoints (sha256)
            assert n in fz_if, f"{n} is not a frozen interface"
            assert sha256_file(ROOT / fz_if[n]["file"]) == frozen["config"]["input_sha256"][fz_if[n]["file"]], n
        out = RES2 / "confirm" / f"s9_{a.set}_{a.tag}"
        if (out / "per_doc.parquet").exists():
            raise SystemExit(f"{out} exists: confirmation runs once")
    else:
        assert a.set not in FORBIDDEN, "confirmation sets are only read by v2_confirm.py (or --confirm for Stage 7/9)"
        out = RES2 / "explore" / f"sweep_{a.set}_{a.tag}"
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    model = load_model("ByteDance/Ouro-1.4B")
    fp0 = param_fingerprint(model)
    lm = OuroLoop(model)
    bank = BasisBank("wt_calib")
    ss = SeqSet.load(DATA / f"{a.set}.npz")
    fams = a.families.split(",")
    v1l = {}
    for f in [x for x in a.v1_learned.split(",") if x]:
        v1l[f"v1{f.replace('learned_', '_')}"] = torch.load(CACHE / "bases" / f"{f}.pt", weights_only=False)["U"].float().cuda()
    ifaces = {}
    for n in [x for x in a.ifaces.split(",") if x]:
        for w in a.if_which.split(","):
            ifaces[(n, w)] = load_interface(CACHE2 / "ifaces" / f"{n}.pt", which=w)[0].eval()
    s9if = {n: load_interface(CACHE2 / "ifaces" / f"{n}.pt", which="best_kl")[0].eval() for n in a.s9_ifaces.split(",") if n}
    methods = s9_methods(bank, v1l, s9if) if ({"s9", "s9cal", "s9upd"} & set(fams)) else {}
    if a.s9_only_ifaces:
        methods = {k: v for k, v in methods.items() if k in s9if}
    betas = calib_betas(a.calib, methods) if "s9cal" in fams else {}
    meta = {"set": a.set, "families": fams, "git": git_commit(),
            "frozen_config_sha256": frozen["file_sha256"] if frozen else None}
    if "s7" in fams:
        write_json(out / "identities.json", s7_identities(lm, ss))
    if betas:
        write_json(out / "betas.json", {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in betas.items()})
    twins = {}
    if "s8twin" in fams:
        twins = {f"dpca{r}": (bank.top("d1", r), r) for r in (32, 128, 512, 1024)}
        for nm, U in v1l.items():
            twins[nm] = (U, U.shape[1])

    def pols(idx, B):
        ps = [Policy("BASE|full4")]
        if "s7" in fams:
            ps += [p for p in s7_policies() if p.name != "BASE|full4"]
        if "s8b1" in fams:
            ps += s8_policies(idx, "b1", RANKS8, (0, 1, 2), CONDS, (0, 1))
        if "s8b2" in fams:
            ps += s8_policies(idx, "b2", RANKS8_SUB, (0, 1, 2), ["G2", "G3", "G4", "G5", "G7"], (0,))
        if "s8b12" in fams:
            ps += s8_policies(idx, "b12", RANKS8_SUB, (0, 1, 2), ["G2", "G3", "G4", "G5", "G7"], ())
        if "s8twin" in fams:
            ps += s8_policies(idx, "b1", [], (), [], (), extra_bases=twins)
        if "s9" in fams:
            ps += s9_policies(idx, methods)
        if "s9upd" in fams:
            ps += s9upd_policies(idx, methods)
        if "s9cal" in fams:
            ps += s9cal_policies(idx, betas, methods)
        if "if" in fams:
            for (n, w), iface in ifaces.items():
                tag = "kl" if w == "best_kl" else ("nll" if w == "best_nll" else "final")
                ps.append(Policy(f"IF|{n}|b12|{tag}", {k: IfaceTransition(iface, k) for k in (1, 2)}))
                if a.if_single:
                    for p, ks in (("b1", (1,)), ("b2", (2,))):
                        ps.append(Policy(f"IF|{n}|{p}|{tag}", {k: IfaceTransition(iface, k) for k in ks}))
            for nm, U in v1l.items():
                ps.append(Policy(f"IF|{nm}|b12|v1", {k: Transition("bottleneck", U=U) for k in (1, 2)}))
            for r in (32, 64, 128):
                ps.append(Policy(f"BN|pca|b12|r{r}", {k: Transition("bottleneck", U=bank.top("cpool23", r)) for k in (1, 2)}))
        seen = set()
        uniq = []
        for p in ps:
            if p.name not in seen:
                seen.add(p.name)
                uniq.append(p)
        return uniq

    n_pol = len(pols(np.array([0]), 1))
    print(f"{n_pol} policies on {a.set} ({fams})", flush=True)
    df, dg = evaluate(lm, ss, pols, batch_size=a.bs, track=True, log_every=1, tag=a.tag)
    df.to_parquet(out / "per_doc.parquet")
    dg.to_parquet(out / "diag.parquet")
    fp1 = param_fingerprint(model)
    write_json(out / "meta.json", {**meta, "n_policies": n_pol, "frozen_backbone_ok": fp0 == fp1,
                                   "ifaces": sorted({n for n, _ in ifaces}), "s9_ifaces": list(s9if),
                                   "elapsed_s": time.time() - t0})
    job_info({"script": "v2_sweep", "set": a.set, "tag": a.tag})
    print("done", time.time() - t0, "frozen ok", fp0 == fp1)


if __name__ == "__main__":
    main()
