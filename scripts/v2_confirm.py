"""Pilot v2 Stage 13 confirmation (GPU): evaluates the FROZEN configuration (configs/pilot_v2_confirm.json) once.

  scripts/slurm/submit_v2.sh --name c2-lm --time 00:40:00 -- scripts/v2_confirm.py --lm
  scripts/slurm/submit_v2.sh --name c2-mc --time 01:00:00 -- scripts/v2_confirm.py --mc [--tasks mc2_piqa,...]

Refuses to start if the frozen config, any input file hash (data, manifest, v1 bases, v2 interface checkpoints) or the
model revision differs, or if tracked code/config is dirty. Refuses to overwrite existing confirmation results.
The multiple-choice scorer is the v1 scorer (looprank.mc.score with default arguments); per-row log-likelihoods are
also stored so that margins can be analysed without re-scoring.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank import mc as MC  # noqa: E402
from looprank.bases import BasisBank  # noqa: E402
from looprank.common import DATA, RES2, ROOT, job_info, sha256_file, write_json  # noqa: E402
from looprank.data import SeqSet  # noqa: E402
from looprank.engine import evaluate  # noqa: E402
from looprank.freeze import verify_frozen  # noqa: E402
from looprank.interfaces import IfaceTransition, load_interface  # noqa: E402
from looprank.loops import OuroLoop, Policy, Transition  # noqa: E402
from looprank.model_io import MODEL_REVISIONS, load_model, param_fingerprint  # noqa: E402

CFG = ROOT / "configs" / "pilot_v2_confirm.json"


def build(spec, bank, v1, ifaces):
    k, name = spec["kind"], spec["name"]
    if k == "full":
        return Policy(name) if spec.get("t", 4) == 4 else Policy(name, readout_at=spec["t"])
    if k == "static":
        return Policy(name, static_only=True)
    bnds = spec.get("boundaries", [1, 2])
    if k == "pca":
        return Policy(name, {b: Transition("bottleneck", U=bank.top(spec["key"], spec["rank"])) for b in bnds})
    if k == "v1":
        return Policy(name, {b: Transition("bottleneck", U=v1[spec["file"]]) for b in bnds})
    if k == "iface":
        it = ifaces[spec["iface"]]
        return Policy(name, {b: IfaceTransition(it, b) for b in bnds})
    raise ValueError(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm", action="store_true")
    ap.add_argument("--mc", action="store_true")
    ap.add_argument("--ouro26", action="store_true", help="P1: Ouro-2.6B block of the frozen config (LM sets only)")
    ap.add_argument("--sets", default="", help="subset of the frozen lm_sets (default: all)")
    ap.add_argument("--tasks", default="", help="subset of the frozen mc_tasks (default: all)")
    a = ap.parse_args()
    t0 = time.time()
    fz = verify_frozen(CFG)
    cfg = fz["config"]
    for rel, h in cfg["input_sha256"].items():
        got = sha256_file(ROOT / rel)
        if got != h:
            raise RuntimeError(f"input hash mismatch for {rel}: {got} != {h}")
    out = RES2 / "confirm"
    out.mkdir(parents=True, exist_ok=True)
    if a.ouro26:
        return run_ouro26(cfg, fz, out, t0)
    assert cfg["model"]["revision"] == MODEL_REVISIONS[cfg["model"]["id"]]
    model = load_model(cfg["model"]["id"])
    fp0 = param_fingerprint(model)
    assert fp0 == cfg["model"]["param_fingerprint"], "backbone fingerprint differs from the frozen one"
    lm = OuroLoop(model)
    bank = BasisBank("wt_calib")
    v1 = {f: torch.load(ROOT / rel, weights_only=False)["U"].float().cuda() for f, rel in cfg["v1_files"].items()}
    ifaces = {n: load_interface(ROOT / s["file"], which=s["which"])[0].eval() for n, s in cfg["ifaces"].items()}
    meta = {"frozen_config_sha256": fz["file_sha256"], "run_commit": fz["run_commit"], "t0": time.strftime("%F %T")}
    if a.lm:
        pols = [build(s, bank, v1, ifaces) for s in cfg["lm_policies"]]
        sets = [s for s in cfg["lm_sets"] if not a.sets or s in a.sets.split(",")]
        for name in sets:
            d = out / f"lm_{name}"
            if (d / "per_doc.parquet").exists():
                raise RuntimeError(f"{d} exists: confirmation runs once")
            d.mkdir(parents=True, exist_ok=True)
            ss = SeqSet.load(DATA / f"{name}.npz")
            tt = time.time()
            df, dg = evaluate(lm, ss, lambda idx, B: pols, batch_size=32, track=True, log_every=1, tag=name)
            df.to_parquet(d / "per_doc.parquet")
            dg.to_parquet(d / "diag.parquet")
            write_json(d / "meta.json", {**meta, "set": name, "role": cfg["lm_sets"][name], "n_policies": len(pols),
                                         "seconds": time.time() - tt})
    if a.mc:
        pols = [build(s, bank, v1, ifaces) for s in cfg["mc_policies"]]
        tasks = [t for t in cfg["mc_tasks"] if not a.tasks or t in a.tasks.split(",")]
        for task in tasks:
            spec = cfg["mc_tasks"][task]
            d = out / f"mc_{task}"
            if (d / "per_item.parquet").exists():
                raise RuntimeError(f"{d} exists: confirmation runs once")
            d.mkdir(parents=True, exist_ok=True)
            items = MC.load_mc(ROOT / spec["file"], spec.get("n_items"), spec.get("seed"))
            tt = time.time()
            ll, rows = MC.score(lm, items, pols, pad_id=cfg["pad_id"])
            recs = []
            for p in pols:
                acc, accn = MC.accuracy(items, rows, ll[p.name])
                recs.append(pd.DataFrame({"policy": p.name, "pos": range(len(items)), "item": [it["id"] for it in items],
                                          "acc": acc, "acc_norm": accn}))
            pd.concat(recs).to_parquet(d / "per_item.parquet")
            rw = pd.DataFrame({"pos": [r[0] for r in rows], "choice": [r[1] for r in rows], "cont_len": [r[4] for r in rows],
                               "char_len": [r[5] for r in rows], "gold": [items[r[0]]["gold"] for r in rows]})
            for p in pols:
                rw[f"ll|{p.name}"] = ll[p.name]
            rw.to_parquet(d / "rows.parquet")
            write_json(d / "meta.json", {**meta, "task": task, "role": spec["role"], "n_items": len(items),
                                         "seconds": time.time() - tt})
            print(task, len(items), "items", time.time() - tt, flush=True)
    ok = fp0 == param_fingerprint(model)
    tag = ("lm" if a.lm else "") + ("mc" if a.mc else "") + (f"_{a.sets or a.tasks}".replace(",", "+") if (a.sets or a.tasks) else "")
    write_json(out / f"run_{tag}.json", {**meta, "frozen_backbone_ok": ok, "elapsed_s": time.time() - t0})
    job_info({"script": "v2_confirm", "lm": a.lm, "mc": a.mc})
    print("done", time.time() - t0, "frozen backbone ok", ok)


def run_ouro26(cfg, fz, out, t0):
    oc = cfg["ouro26"]
    assert oc is not None, "no Ouro-2.6B block in the frozen config"
    assert oc["model"]["revision"] == MODEL_REVISIONS[oc["model"]["id"]]
    model = load_model(oc["model"]["id"])
    fp0 = param_fingerprint(model)
    assert fp0 == oc["model"]["param_fingerprint"], "2.6B backbone fingerprint differs from the frozen one"
    lm = OuroLoop(model)
    bank = BasisBank(oc["calib"])
    ifaces = {n: load_interface(ROOT / s["file"], which=s["which"])[0].eval() for n, s in oc["ifaces"].items()}
    pols = [build(s, bank, {}, ifaces) for s in oc["lm_policies"]]
    meta = {"frozen_config_sha256": fz["file_sha256"], "run_commit": fz["run_commit"], "t0": time.strftime("%F %T"),
            "model": oc["model"]["id"]}
    for name in oc["lm_sets"]:
        d = out / f"ouro26_lm_{name}"
        if (d / "per_doc.parquet").exists():
            raise RuntimeError(f"{d} exists: confirmation runs once")
        d.mkdir(parents=True, exist_ok=True)
        ss = SeqSet.load(DATA / f"{name}.npz")
        tt = time.time()
        df, dg = evaluate(lm, ss, lambda idx, B: pols, batch_size=16, track=True, log_every=1, tag=name)
        df.to_parquet(d / "per_doc.parquet")
        dg.to_parquet(d / "diag.parquet")
        write_json(d / "meta.json", {**meta, "set": name, "n_policies": len(pols), "seconds": time.time() - tt})
    ok = fp0 == param_fingerprint(model)
    write_json(out / "run_ouro26.json", {**meta, "frozen_backbone_ok": ok, "elapsed_s": time.time() - t0})
    job_info({"script": "v2_confirm", "ouro26": True})
    print("done", time.time() - t0, "frozen backbone ok", ok)


if __name__ == "__main__":
    main()
