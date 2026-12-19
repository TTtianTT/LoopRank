"""Stage 20 efficiency benchmark (GPU, PILOT_V3_PLAN.md §12). Same GPU type, same implementation (compiled F_θ).

Per architecture: teacher-forced forward tokens/s (batch 64 x 512, no grad), forward latency at batch 8 x 512
(median of 50), inference peak memory at both batch sizes, training step time + training peak memory (batch 128 x
512, 20 steps), analytic FLOPs and parameters, and persistent per-token state sizes:
  - recurrent state between loops: A = d (current state); B/C/D = d (anchor b) + r (z)
  - KV cache for autoregressive decoding: loops x layers x 2 x d per token (identical for A4 and B/C/D with T = 4)
Teacher-forced forward throughput is NOT autoregressive decoding speed.
"""
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looprank.pretrain.flops import flops_per_token, param_counts  # noqa: E402
from looprank.pretrain.model import ArchConfig, LMConfig, LoopLM  # noqa: E402
from looprank.pretrain.train import RES3, RunConfig, make_optimizer  # noqa: E402

dev = "cuda"
ARCHS = {"A2": ArchConfig("A", 2), "A3": ArchConfig("A", 3), "A4": ArchConfig("A", 4),
         "B16": ArchConfig("B", 4, r=16), "B64": ArchConfig("B", 4, r=64), "B256": ArchConfig("B", 4, r=256),
         "C64": ArchConfig("C", 4, r=64, gate="token"), "C64const": ArchConfig("C", 4, r=64, gate="const"),
         "D64": ArchConfig("B", 4, r=64, fixed_U=True)}


def timeit(fn, n):
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return ts


def main():
    lm = LMConfig()
    out = {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "archs": {}}
    g = torch.Generator().manual_seed(0)
    for name, arch in ARCHS.items():
        m = LoopLM(lm, arch, seed=0).to(dev)
        m.stack_fn = torch.compile(m.stack, dynamic=False)
        rec = {"params": param_counts(lm, arch), "flops": flops_per_token(lm, arch)}
        d, r = lm.d, (arch.r if arch.kind != "A" else 0)
        rec["state_per_token"] = {"between_loops_values": d + r if arch.kind != "A" else d,
                                  "static_anchor_values": d if arch.kind != "A" else 0, "dynamic_values": r if arch.kind != "A" else d,
                                  "kv_cache_values": arch.loops * lm.n_layers * 2 * d,
                                  "between_loops_bytes_bf16": 2 * (d + r if arch.kind != "A" else d)}
        m.eval()
        for bs in (64, 8):
            x = torch.randint(0, lm.vocab, (bs, 512), generator=g).to(dev)

            def fwd():
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    m(x)
            for _ in range(3):
                fwd()
            torch.cuda.reset_peak_memory_stats()
            ts = timeit(fwd, 30 if bs == 64 else 50)
            key = f"fwd_bs{bs}"
            rec[key] = {"median_ms": 1000 * float(np.median(ts)), "tokens_per_s": bs * 512 / float(np.median(ts)),
                        "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30}
        m.train()
        opt = make_optimizer(m, RunConfig(name="bench"))
        x = torch.randint(0, lm.vocab, (128, 513), generator=g).to(dev)

        def step():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _, _ = m(x[:, :-1], x[:, 1:])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            m.retract_()
        for _ in range(3):
            step()
        torch.cuda.reset_peak_memory_stats()
        ts = timeit(step, 20)
        rec["train_step"] = {"median_ms": 1000 * float(np.median(ts)), "tokens_per_s": 65536 / float(np.median(ts)),
                             "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30}
        out["archs"][name] = rec
        print(name, json.dumps({k: v for k, v in rec.items() if k.startswith(("fwd", "train"))}), flush=True)
        del m, opt
        torch.cuda.empty_cache()
    od = RES3 / "confirm"
    od.mkdir(parents=True, exist_ok=True)
    (od / "efficiency.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
