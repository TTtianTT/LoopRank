"""Stage 6 dense reference (GPU, P1, exploratory): Qwen2.5-1.5B (28 layers) cut into 4 blocks of 7 layers.
Audit (explicit blocks == official logits), block-update moments on the Qwen-tokenised wt_calib, and the
Stage-2 / Stage-4 interventions of the Ouro study applied to block updates on qwen_wt_dev and qwen_wt_confirm.
  scripts/slurm/submit.sh --name s6-dense --time 00:30:00 -- scripts/stage6_dense.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage0_audit import cmp  # noqa: E402
from stage1_moments import objects  # noqa: E402
from looprank import linalg as LA  # noqa: E402
from looprank.bases import BasisBank, random_basis  # noqa: E402
from looprank.common import CACHE, DATA, RES, job_info, write_json  # noqa: E402
from looprank.data import SeqSet, batches  # noqa: E402
from looprank.dense import DenseBlocks  # noqa: E402
from looprank.engine import evaluate  # noqa: E402
from looprank.loops import Policy, Transition, natural_trajectory  # noqa: E402
from looprank.metrics import shift_labels  # noqa: E402
from looprank.model_io import load_model, param_fingerprint  # noqa: E402

QWEN = "Qwen/Qwen2.5-1.5B"
OBJ = ["h0", "h1", "h2", "h3", "h4", "d0", "d1", "d2", "d3", "c2", "c3"]
RANKS = [8, 16, 32, 64, 128, 256, 512, 1024]
POS = {"b1": (1,), "b2": (2,), "b3": (3,), "b12": (1, 2)}


def policies(bank, d):
    out = [Policy("BASE|full"), Policy("BASE|static", static_only=True)]
    for t in (1, 2, 3):
        out.append(Policy(f"BASE|readout{t}", readout_at=t))      # logit lens at a block boundary (diagnostic)
    for pos, ks in POS.items():
        out.append(Policy(f"S2|zero|{pos}|r0", {k: Transition("zero") for k in ks}))       # = skip those blocks
        for r in RANKS:
            out.append(Policy(f"S2|dpca|{pos}|r{r}", {k: Transition("proj", U=bank.top(f"d{k}", r)) for k in ks}))
            if pos in ("b1", "b12"):
                out.append(Policy(f"S2|rand|{pos}|r{r}|s0", {k: Transition("proj", U=random_basis(0, r, d=d)) for k in ks}))
                out.append(Policy(f"S2|scal_fix|{pos}|r{r}", {k: Transition("scal_fix", alpha=bank.alpha(f"d{k}", r)) for k in ks}))
    out.append(Policy("S4|static|b12|r0", {k: Transition("bottleneck", U=bank.top("cpool23", 0)) for k in (1, 2)}))
    for r in RANKS:
        out.append(Policy(f"S4|bn_cpca|b12|r{r}", {k: Transition("bottleneck", U=bank.top("cpool23", r)) for k in (1, 2)}))
        out.append(Policy(f"S4|bn_cpca_ls|b12|r{r}", {1: Transition("bottleneck", U=bank.top("c2", r)),
                                                     2: Transition("bottleneck", U=bank.top("c3", r))}))
        out.append(Policy(f"S4|bn_rand|b12|r{r}|s0", {k: Transition("bottleneck", U=random_basis(0, r, d=d)) for k in (1, 2)}))
    return out


def main():
    t0 = time.time()
    out = RES / "stage6" / "qwen"
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(QWEN)
    fp0 = param_fingerprint(model)
    lm = DenseBlocks(model, T=4)
    rep = {"model": QWEN, "T": lm.T, "layers_per_block": lm.per, "d": lm.d}
    # ---------------- audit: explicit blocks vs official forward
    dev = SeqSet.load(DATA / "qwen_wt_dev.npz")
    _, ids, am = next(batches(dev, 8))
    ids_d, am_d = ids.to(lm.device), am.to(lm.device)
    labels, valid = shift_labels(ids_d, am_d)
    with torch.no_grad():
        off = model(input_ids=ids_d, attention_mask=am_d, use_cache=False).logits
        ctx = lm.prepare(ids, am)
        traj = natural_trajectory(lm, ctx)
        rep["audit_official_vs_explicit_logits"] = cmp(lm.readout(traj[lm.T]), off, valid.bool())
    print(rep, flush=True)
    # ---------------- moments on the calibration documents
    ss = SeqSet.load(DATA / "qwen_wt_calib.npz")
    M = {k: LA.Moments(lm.d, device="cuda") for k in OBJ}
    norms = {f"h{t}": [] for t in range(5)} | {f"d{t}": [] for t in range(4)}
    with torch.no_grad():
        for idx, ids, am in batches(ss, 32):
            ctx = lm.prepare(ids, am)
            real = ctx["attention_mask"].bool()
            o = objects(natural_trajectory(lm, ctx))
            for k in OBJ:
                M[k].update(o[k][real])
            for k in norms:
                norms[k].append(o[k][real].norm(dim=-1).cpu())
    st = {k: m.state() for k, m in M.items()}
    torch.save(st, CACHE / "moments" / "qwen_wt_calib.pt")
    spec = {}
    for k in ("d1", "d2", "d3", "c2", "c3", "h1", "h2"):
        w, _ = LA.eig_desc(M[k].second_moment())
        spec[k] = LA.spectrum_stats(w.cpu().numpy())
    nrm = {k: float(torch.cat(v).mean()) for k, v in norms.items()}
    rep["spectrum_uncentered"] = spec
    rep["mean_norms"] = nrm
    rep["rel_update_norm"] = {f"d{t}/h{t}": nrm[f"d{t}"] / nrm[f"h{t}"] for t in range(1, 4)}
    write_json(out / "audit_spectrum.json", rep)
    # ---------------- interventions
    bank = BasisBank("qwen_wt_calib")
    pols = policies(bank, lm.d)
    print(len(pols), "policies", flush=True)
    for name in ("qwen_wt_dev", "qwen_wt_confirm"):
        d = out / f"sweep_{name}"
        d.mkdir(parents=True, exist_ok=True)
        ss = SeqSet.load(DATA / f"{name}.npz")
        df, dg = evaluate(lm, ss, lambda idx, B: pols, batch_size=32, track=True, log_every=2, tag=name)
        df.to_parquet(d / "per_doc.parquet")
        dg.to_parquet(d / "diag.parquet")
        write_json(d / "meta.json", {"model": QWEN, "set": name, "n_policies": len(pols)})
    rep["frozen_backbone_ok"] = fp0 == param_fingerprint(model)
    rep["elapsed_s"] = time.time() - t0
    write_json(out / "audit_spectrum.json", rep)
    job_info({"script": "stage6_dense"})
    print("done", time.time() - t0, "frozen ok", rep["frozen_backbone_ok"])


if __name__ == "__main__":
    main()
