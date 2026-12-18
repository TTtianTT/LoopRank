"""Stage 5 confirmation (GPU): evaluates the FROZEN configuration (configs/pilot_v1_confirm.json) once on the held-out
confirmation sets (wt_confirm, c4_confirm) and, with --mc, on the downstream tasks.

  scripts/slurm/submit.sh --name confirm-lm --time 00:30:00 -- scripts/confirm.py --lm
  scripts/slurm/submit.sh --name confirm-mc --time 01:00:00 -- scripts/confirm.py --mc
Refuses to start if the frozen config, any basis file or any data file hash differs, or if the tree is dirty.
Refuses to overwrite existing confirmation results.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank import mc as MC  # noqa: E402
from looprank.bases import GRAD_POOLS, BasisBank, random_basis  # noqa: E402
from looprank.common import CACHE, DATA, RES, ROOT, job_info, seed_for, sha256_file, write_json  # noqa: E402
from looprank.data import SeqSet  # noqa: E402
from looprank.engine import evaluate, rows_perm  # noqa: E402
from looprank.freeze import verify_frozen  # noqa: E402
from looprank.loops import OuroLoop, Policy, Transition  # noqa: E402
from looprank.model_io import MODEL_REVISIONS, load_model, param_fingerprint  # noqa: E402

CFG = ROOT / "configs" / "pilot_v1_confirm.json"


def build_policy(spec, bank, gbank, learned, perm=None):
    """spec: {name, kind, ...} from the frozen config."""
    k = spec["kind"]
    name = spec["name"]
    if k == "full":
        return Policy(name)
    if k == "static":
        return Policy(name, static_only=True)
    if k == "readout":
        return Policy(name, readout_at=spec["t"])
    r = spec.get("rank")
    if k == "bottleneck":
        src = spec["basis"]
        bnds = spec.get("boundaries", [1, 2])
        if src == "random":
            U = {b: random_basis(spec["seed"], r) for b in bnds}
        elif src == "pca":
            U = {b: bank.top(spec["key"], r) for b in bnds}
        elif src == "pca_ls":
            U = {b: bank.top(spec["keys"][str(b)], r) for b in bnds}
        elif src == "grad":
            U = {b: gbank.top(spec["key"], r) for b in bnds}
        elif src == "learned":
            U = {b: learned[spec["file"]] for b in bnds}
        else:
            raise ValueError(src)
        return Policy(name, {b: Transition("bottleneck", U=U[b]) for b in bnds})
    if k == "proj":   # Stage-2 update projection at the given boundaries
        bnds = spec["boundaries"]
        if spec["basis"] == "random":
            return Policy(name, {b: Transition("proj", U=random_basis(spec["seed"], r)) for b in bnds})
        return Policy(name, {b: Transition("proj", U=bank.top(spec["key"].format(k=b), r)) for b in bnds})
    if k == "zero":
        return Policy(name, {b: Transition("zero") for b in spec["boundaries"]})
    if k == "noanchor":
        return Policy(name, {b: Transition("noanchor", U=bank.top(spec["key"], r)) for b in (1, 2)})
    if k == "scal_fix":
        return Policy(name, {b: Transition("scal_fix", alpha=bank.alpha(spec["key"].format(k=b), r)) for b in spec["boundaries"]})
    if k == "bn_shuffle":
        return Policy(name, {b: Transition("bn_shuffle", U=bank.top(spec["key"], r), perm=perm) for b in (1, 2)})
    raise ValueError(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm", action="store_true")
    ap.add_argument("--mc", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    fz = verify_frozen(CFG)
    cfg = fz["config"]
    # hashes of every input the confirmation depends on
    for rel, h in cfg["input_sha256"].items():
        got = sha256_file(ROOT / rel)
        if got != h:
            raise RuntimeError(f"input hash mismatch for {rel}: {got} != {h}")
    assert cfg["model"]["revision"] == MODEL_REVISIONS[cfg["model"]["id"]]
    out = RES / "confirm"
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(cfg["model"]["id"])
    fp0 = param_fingerprint(model)
    lm = OuroLoop(model)
    bank = BasisBank("wt_calib")
    gbank = BasisBank("grads_wt_calib", pools=GRAD_POOLS)
    learned = {f: torch.load(CACHE / "bases" / f, weights_only=False)["U"].float().cuda() for f in cfg["learned_files"]}
    meta = {"frozen_config_sha256": fz["file_sha256"], "run_commit": fz["run_commit"], "t0": time.strftime("%F %T")}
    if a.lm:
        static_specs = [s for s in cfg["lm_policies"] if s["kind"] != "bn_shuffle"]
        shuf_specs = [s for s in cfg["lm_policies"] if s["kind"] == "bn_shuffle"]
        pols = [build_policy(s, bank, gbank, learned) for s in static_specs]

        def pols_fn(idx, B):
            perm = rows_perm(B, seed_for("shuffle", int(idx[0]), B))
            return pols + [build_policy(s, bank, gbank, learned, perm=perm) for s in shuf_specs]

        for name in cfg["lm_sets"]:
            d = out / f"lm_{name}"
            if (d / "per_doc.parquet").exists():
                raise RuntimeError(f"{d} exists: confirmation runs once")
            d.mkdir(parents=True, exist_ok=True)
            ss = SeqSet.load(DATA / f"{name}.npz")
            df, dg = evaluate(lm, ss, pols_fn, batch_size=32, track=True, log_every=1, tag=name)
            df.to_parquet(d / "per_doc.parquet")
            dg.to_parquet(d / "diag.parquet")
            write_json(d / "meta.json", {**meta, "set": name, "n_policies": len(pols) + len(shuf_specs)})
    if a.mc:
        pols = [build_policy(s, bank, gbank, learned) for s in cfg["mc_policies"]]
        for task, spec in cfg["mc_tasks"].items():
            d = out / f"mc_{task}"
            if (d / "per_item.parquet").exists():
                raise RuntimeError(f"{d} exists: confirmation runs once")
            d.mkdir(parents=True, exist_ok=True)
            items = MC.load_mc(DATA / f"mc_{task}.jsonl.gz", spec.get("n_items"), spec.get("seed"))
            tt = time.time()
            ll, rows = MC.score(lm, items, pols, pad_id=cfg["pad_id"])
            recs = []
            for p in pols:
                acc, accn = MC.accuracy(items, rows, ll[p.name])
                recs.append(pd.DataFrame({"policy": p.name, "item": [it["id"] for it in items], "acc": acc, "acc_norm": accn}))
            pd.concat(recs).to_parquet(d / "per_item.parquet")
            write_json(d / "meta.json", {**meta, "task": task, "n_items": len(items), "seconds": time.time() - tt})
            print(task, len(items), "items", time.time() - tt, flush=True)
    ok = fp0 == param_fingerprint(model)
    write_json(out / f"run_{'lm' if a.lm else ''}{'mc' if a.mc else ''}.json", {**meta, "frozen_backbone_ok": ok,
                                                                               "elapsed_s": time.time() - t0})
    job_info({"script": "confirm", "lm": a.lm, "mc": a.mc})
    print("done", time.time() - t0, "frozen backbone ok", ok)


if __name__ == "__main__":
    main()
