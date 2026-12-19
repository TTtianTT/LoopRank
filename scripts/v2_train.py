"""Pilot v2 Stages 10–12 (GPU): train compression interfaces on shared data streams.

  scripts/slurm/submit_v2.sh --name s10-r128-s0 --time 01:00:00 -- scripts/v2_train.py --config configs/v2_runs/<job>.json

Config JSON:
  {"job": str, "streams": [{"key", "dataset", "seed", "bs"}], "es_set": "es2", "eval_every": 50, "patience": 8,
   "group": 4, "runs": [{"name", "family", "r", "gate"?, "init", "stream", "max_steps", "lr_frame", "lr_core", "lr_gate"}]}
init: 'pca' (v1 cpool23 PCA of wt_calib) | 'rand' | 'v1:<file in cache/pilot_v1/bases>' |
      'm1:<v2 run name>' (frames from that run's KL-selected checkpoint, core = I) |
      'cont:<v2 run name>' (continue that run's KL-selected state; its steps count as prior_steps)
Writes cache/pilot_v2/ifaces/<name>.pt (best_kl / best_nll / final states) and results/pilot_v2/explore/train/<name>.json.
dev2 / confirm2 / cross2 are never read here.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank.bases import BasisBank  # noqa: E402
from looprank.common import CACHE, CACHE2, DATA, RES2, git_commit, job_info, sha256_file, write_json  # noqa: E402
from looprank.data import SeqSet  # noqa: E402
from looprank.interfaces import IfaceSpec, Interface, build_interface, load_interface, save_interface  # noqa: E402
from looprank.loops import OuroLoop  # noqa: E402
from looprank.model_io import load_model, param_fingerprint  # noqa: E402
from looprank.trainer import Run, Stream, train  # noqa: E402

FORBIDDEN = {"dev2", "confirm2", "cross2", "wt_dev", "wt_confirm", "c4_confirm"}


def make_iface(spec, init, U_pca, seed):
    if init == "pca":
        return build_interface(spec, "pca", U_pca=U_pca), 0, {}
    if init == "rand":
        return build_interface(spec, "rand", rand_seed=seed), 0, {}
    src, ref = init.split(":", 1)
    if src == "v1":
        U = torch.load(CACHE / "bases" / ref, weights_only=False)["U"].float()
        assert U.shape[1] == spec.r
        return build_interface(spec, "m1", U_m1=U), 0, {"init_file": ref,
                                                         "init_sha256": sha256_file(CACHE / "bases" / ref)}
    path = CACHE2 / "ifaces" / f"{ref}.pt"
    src_iface, obj = load_interface(path, which="best_kl")
    info = {"init_file": str(path), "init_sha256": sha256_file(path), "init_run_best_kl_step": obj["meta"]["best_kl_step"],
            "init_run_prior_steps": obj["meta"].get("prior_steps", 0)}
    prior = obj["meta"]["best_kl_step"] + obj["meta"].get("prior_steps", 0)
    if src == "m1":
        U = src_iface.Q("U").detach()
        assert U.shape[1] == spec.r
        return build_interface(spec, "m1", U_m1=U), prior, info
    if src == "cont":
        assert src_iface.spec.family == spec.family and src_iface.spec.r == spec.r
        return src_iface, prior, info
    raise ValueError(init)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    t0 = time.time()
    model_id = cfg.get("model", "ByteDance/Ouro-1.4B")      # Ouro-2.6B: P1 replication (same tokenizer, v1 Stage 6)
    model = load_model(model_id)
    fp0 = param_fingerprint(model)
    lm = OuroLoop(model)
    U_pca = BasisBank(cfg.get("calib", "wt_calib")).top("cpool23", 512)   # v1 moments of that model
    streams = {}
    for s in cfg["streams"]:
        assert s["dataset"] not in FORBIDDEN, s
        ss = SeqSet.load(DATA / f"{s['dataset']}.npz")
        assert (ss.lengths == ss.lengths.max()).all(), "training streams must be full-length (no padding)"
        streams[s["key"]] = Stream(s["key"], ss, int(s["seed"]), int(s.get("bs", 8)))
        if int(s.get("skip", 0)):
            streams[s["key"]].skip(int(s["skip"]))
    assert cfg.get("es_set", "es2") not in FORBIDDEN
    es = SeqSet.load(DATA / f"{cfg.get('es_set', 'es2')}.npz")
    runs = []
    for rc in cfg["runs"]:
        spec = IfaceSpec(rc["family"], int(rc["r"]), gate=rc.get("gate"))
        iface, prior, info = make_iface(spec, rc["init"], U_pca, int(rc.get("init_seed", 0)))
        runs.append(Run(rc["name"], iface, rc["stream"], int(rc["max_steps"]), float(rc.get("lr_frame", 1e-2)),
                        float(rc.get("lr_core", 1e-2)), float(rc.get("lr_gate", 1e-2)), prior,
                        meta={"init": rc["init"], **info, "spec": spec.__dict__, "config": rc}))
    recs, job, bests = train(lm, streams, runs, es, eval_every=int(cfg.get("eval_every", 50)),
                             patience=int(cfg.get("patience", 8)), group=int(cfg.get("group", 4)),
                             es_bs=int(cfg.get("es_bs", 16)))
    (CACHE2 / "ifaces").mkdir(parents=True, exist_ok=True)
    out = RES2 / "explore" / "train"
    out.mkdir(parents=True, exist_ok=True)
    fp1 = param_fingerprint(model)
    for r in runs:
        rec = recs[r.name]
        rec["frozen_backbone_ok"] = fp0 == fp1
        rec["job"] = cfg["job"]
        rec["model"] = model_id
        rec["backbone_fingerprint"] = fp0
        path = CACHE2 / "ifaces" / f"{r.name}.pt"
        torch.save({"spec": r.iface.spec.__dict__, "best_kl": bests[r.name]["kl"]["state"],
                    "best_nll": bests[r.name]["nll"]["state"],
                    "final": {k: v.detach().cpu() for k, v in r.iface.state_dict().items()},
                    "meta": {k: rec[k] for k in ("best_kl_step", "best_nll_step", "prior_steps", "steps_run", "stop_reason")}},
                   path)
        rec["checkpoint"] = str(path.relative_to(path.parents[3]))
        rec["checkpoint_sha256"] = sha256_file(path)
        write_json(out / f"{r.name}.json", rec)
        print(r.name, {k: rec[k] for k in ("steps_run", "stop_reason", "best_kl_step", "best_kl", "best_nll_step",
                                          "best_nll", "saturation_unproven")}, flush=True)
    write_json(out / f"job_{cfg['job']}.json", {"config": cfg, **job, "frozen_backbone_ok": fp0 == fp1, "git": git_commit(),
                                                "wall_s": time.time() - t0})
    job_info({"script": "v2_train", "job": cfg["job"]})
    print("done", time.time() - t0, "frozen ok", fp0 == fp1)


if __name__ == "__main__":
    main()
