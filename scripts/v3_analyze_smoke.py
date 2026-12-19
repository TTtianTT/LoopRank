"""Stage 15 smoke analysis (CPU): stable throughput, timing breakdown, memory, compile cost, GPU-h budget table."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looprank.pretrain.flops import flops_per_token  # noqa: E402
from looprank.pretrain.model import ArchConfig, LMConfig  # noqa: E402

S = ROOT / "results" / "pilot_v3" / "smoke"
rows = {}
for d in sorted(S.iterdir()):
    if not (d / "summary.json").exists():
        continue
    summ = json.loads((d / "summary.json").read_text())
    log = [json.loads(l) for l in open(d / "log.jsonl")]
    a = [r for r in log if r["step"] >= 20]
    tps = (a[-1]["tokens"] - a[0]["tokens"]) / (a[-1]["train_s"] - a[0]["train_s"])
    util = [r.get("gpu_util_pct") for r in log if r.get("gpu_util_pct") is not None]
    rows[d.name] = {"stable_tokens_per_s": tps, "first_step_s": summ["first_step_s"], "peak_mem_gb": summ["peak_mem_gb"],
                    "profile_ms": summ.get("profile_ms"), "train_flops_per_token": summ["flops"]["train"],
                    "achieved_tflops": tps * summ["flops"]["train"] / 1e12, "gpu_util_pct_mean": float(np.mean(util)) if util else None,
                    "loss_step40": log[-1]["loss"], "params_total": summ["params"]["total"], "device": summ["meta"]["device"]}
lm = LMConfig()
fl = {n: flops_per_token(lm, a)["train"] for n, a in
      {"A2": ArchConfig("A", 2), "A3": ArchConfig("A", 3), "A4": ArchConfig("A", 4), "B64": ArchConfig("B", 4, r=64)}.items()}
best = {}
for mode in ("eager", "compile"):
    m = {k.split("-")[0]: v for k, v in rows.items() if k.endswith(mode)}
    best[mode] = m
speed = {n: best["compile"][n]["stable_tokens_per_s"] / best["eager"][n]["stable_tokens_per_s"]
         for n in best["eager"] if n in best["compile"]}
use_compile = all(v >= 1.15 for v in speed.values()) and len(speed) == 3
mode = "compile" if use_compile else "eager"
tp = {n: best[mode][n]["stable_tokens_per_s"] for n in best[mode]}
tp["A3"] = tp["A4"] * fl["A4"] / fl["A3"]          # estimate (FLOP-proportional); measured in screening
tp["A2"] = tp["A4"] * fl["A4"] / fl["A2"]
budget = {n: {f"{t}M": t * 1e6 / v / 3600 for t in (100, 300, 500, 1000)} for n, v in tp.items()}
out = {"runs": rows, "compile_speedup": speed, "decision_use_compile": use_compile, "mode": mode,
       "tokens_per_s_used": tp, "gpu_h_per_model_excl_eval": budget}
(S / "smoke_analysis.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
