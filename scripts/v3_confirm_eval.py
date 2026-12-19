"""Pilot v3 confirmation evaluation (GPU; only after the confirmation freeze commit is pushed).

Reads configs/pilot_v3/confirm.json (frozen list of models with checkpoint sha256), verifies every checkpoint hash,
and evaluates each model's FINAL checkpoint on confirm3 and cross3 (per-document NLL / top-1 sums). Post-hoc models
(P1: A4 + PCA frame, P2: A4 + learned frame) are rebuilt from the frozen A4 checkpoint and the frozen frame file.

    scripts/v3_confirm_eval.py [--only name1,name2] [--sets confirm3,cross3]
Outputs: results/pilot_v3/confirm/<name>/perdoc_<set>_final.npz, results/pilot_v3/confirm/<name>/summary.json
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looprank.pretrain.data import EvalSet  # noqa: E402
from looprank.pretrain.model import ArchConfig, LMConfig, LoopLM  # noqa: E402
from looprank.pretrain.train import RES3, evaluate  # noqa: E402

dev = "cuda"


def sha256(p, cache={}):
    p = str(p)
    if p not in cache:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        cache[p] = h.hexdigest()
    return cache[p]


def build(entry):
    sd = torch.load(entry["ckpt"], map_location="cpu", weights_only=False)
    cfg = sd["cfg"]
    lm = LMConfig(**cfg["lm"])
    if entry.get("frame"):
        fr = entry["frame"]
        if fr.endswith(".npy"):
            U = np.load(fr)
            m = LoopLM(lm, ArchConfig("B", 4, r=entry["r"]), seed=cfg["seed"], U_init=U)
            missing, unexpected = m.load_state_dict(sd["model"], strict=False)
        else:
            Ur = torch.load(fr, map_location="cpu", weights_only=False)["U_raw"]
            m = LoopLM(lm, ArchConfig("B", 4, r=entry["r"]), seed=cfg["seed"])
            missing, unexpected = m.load_state_dict(sd["model"], strict=False)
            m.U_raw.data.copy_(Ur)
        assert missing == ["U_raw"] and not unexpected, (missing, unexpected)
    else:
        m = LoopLM(lm, ArchConfig(**cfg["arch"]), seed=cfg["seed"])
        m.load_state_dict(sd["model"])
    m = m.to(dev).eval()
    m.stack_fn = torch.compile(m.stack, dynamic=False)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", default=str(ROOT / "configs" / "pilot_v3" / "confirm.json"))
    ap.add_argument("--only", default="")
    ap.add_argument("--sets", default="confirm3,cross3")
    a = ap.parse_args()
    fz = json.loads(Path(a.freeze).read_text())
    only = set(a.only.split(",")) - {""}
    sets = {n: EvalSet(n) for n in a.sets.split(",")}
    for e in fz["models"]:
        if only and e["name"] not in only:
            continue
        out = RES3 / "confirm" / e["name"]
        if all((out / f"perdoc_{n}_final.npz").exists() for n in sets):
            print("skip", e["name"])
            continue
        for key in ("ckpt", "frame"):
            if e.get(key):
                h = sha256(e[key])
                assert h == e[key + "_sha256"], f"{e['name']}: {key} hash mismatch {h} != {e[key + '_sha256']}"
        t0 = time.time()
        m = build(e)
        out.mkdir(parents=True, exist_ok=True)
        summ = {"name": e["name"], "entry": e, "hash_verified": True}
        for n, es in sets.items():
            r = evaluate(m, es, device=dev)
            np.savez(out / f"perdoc_{n}_final.npz", nll_doc=r["nll_doc"], ntok_doc=r["ntok_doc"], top1_doc=r["top1_doc"])
            summ[f"{n}_nll"] = r["nll"]
            summ[f"{n}_top1"] = r["top1"]
        summ["eval_s"] = time.time() - t0
        sfx = "" if sorted(sets) == ["confirm3", "cross3"] else "_" + "_".join(sets)   # e.g. the dev3 reproduction check
        (out / f"summary{sfx}.json").write_text(json.dumps(summ, indent=1))
        print(e["name"], {k: v for k, v in summ.items() if k.endswith(("_nll", "_top1"))}, f"{summ['eval_s']:.0f}s", flush=True)
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
