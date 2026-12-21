"""Pilot v5 evaluation of saved checkpoints (GPU): per-document NLL / top-1 sums on the requested sets (copy of
scripts/v4_eval.py with the v5 results root and v5 checkpoints; random-mask models use the 4 fixed evaluation masks).

    scripts/v5_eval.py --src v4:screen --names S256-s0 --sets dev5 --out reuse_screen
    scripts/v5_eval.py --freeze configs/pilot_v5/confirm.json --sets confirm5,cross5 --out confirm   # after freeze 2

Outputs: results/pilot_v5/<out>/<name>/perdoc_<set>_<tag>.npz and summary_<tag>_<sets>.json. With --src, a name may
carry its own source as <pv>:<stage>/<name> to mix sources in one call.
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
from looprank.pretrain.train import RES5, evaluate  # noqa: E402

dev = "cuda"
CK = {"v3": ROOT / "cache" / "pilot_v3" / "ckpt", "v4": ROOT / "cache" / "pilot_v4" / "ckpt",
      "v5": ROOT / "cache" / "pilot_v5" / "ckpt"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def build(ckpt, arch_override=None):
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = sd["cfg"]
    arch = ArchConfig(**(arch_override or cfg["arch"]))
    m = LoopLM(LMConfig(**cfg["lm"]), arch, seed=cfg["seed"])
    m.load_state_dict(sd["model"])
    m = m.to(dev).eval()
    m.stack_fn = torch.compile(m.stack, dynamic=False)
    return m, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=None, help="v3:<stage> or v4:<stage>")
    ap.add_argument("--names", default="")
    ap.add_argument("--tag", default="final")
    ap.add_argument("--freeze", default=None)
    ap.add_argument("--sets", default="dev4")
    ap.add_argument("--out", required=True, help="output dir (with --freeze: default for entries without 'out')")
    ap.add_argument("--prefix-src", action="store_true", help="output directory name = <pv>-<stage>-<name>")
    a = ap.parse_args()
    sets = {n: EvalSet(n) for n in a.sets.split(",")}
    jobs = []
    if a.freeze:
        fz = json.loads(Path(a.freeze).read_text())
        assert fz.get("frozen") is True, "freeze file not marked frozen"
        only = set(a.names.split(",")) - {""}
        for e in fz["models"]:
            if only and e["name"] not in only:
                continue
            h = sha256(e["ckpt"])
            assert h == e["ckpt_sha256"], f"{e['name']}: checkpoint hash mismatch {h} != {e['ckpt_sha256']}"
            for n in sets:
                want = fz["data"][n]["sha256"]
                got = sha256(ROOT / fz["data"][n]["file"])
                assert got == want, f"{n}: data hash mismatch"
            jobs.append((e["name"], e["ckpt"], h, e.get("out", a.out)))   # freeze: per-model output dir
    else:
        for n in a.names.split(","):
            if ":" in n:
                src, n = n.split("/")
                pv, stage = src.split(":")
            else:
                pv, stage = a.src.split(":")
            p = CK[pv] / stage / n / f"{a.tag}.pt"
            jobs.append((f"{pv}-{stage}-{n}" if a.prefix_src else n, str(p), sha256(p), a.out))
    for name, ckpt, h, od in jobs:
        out = RES5 / od / name
        if all((out / f"perdoc_{n}_{a.tag}.npz").exists() for n in sets):
            print("skip", name, flush=True)
            continue
        t0 = time.time()
        m, sd = build(ckpt)
        out.mkdir(parents=True, exist_ok=True)
        summ = {"name": name, "ckpt": str(ckpt), "ckpt_sha256": h, "hash_verified": bool(a.freeze), "step": sd.get("step"),
                "arch": sd["cfg"]["arch"], "seed": sd["cfg"]["seed"], "tag": a.tag}
        for n, es in sets.items():
            r = evaluate(m, es, device=dev)
            np.savez(out / f"perdoc_{n}_{a.tag}.npz", nll_doc=r["nll_doc"], ntok_doc=r["ntok_doc"], top1_doc=r["top1_doc"])
            summ[f"{n}_nll"] = r["nll"]
            summ[f"{n}_top1"] = r["top1"]
            if "nll_per_mask" in r:
                summ[f"{n}_nll_per_mask"] = r["nll_per_mask"]
        summ["eval_s"] = time.time() - t0
        (out / f"summary_{a.tag}_{'_'.join(sets)}.json").write_text(json.dumps(summ, indent=1))
        print(name, {k: v for k, v in summ.items() if k.endswith(("_nll", "_top1"))}, f"{summ['eval_s']:.0f}s", flush=True)
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
