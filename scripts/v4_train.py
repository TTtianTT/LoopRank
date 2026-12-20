"""Run one or more Pilot v4 training configs sequentially inside ONE GPU allocation (chain).

    scripts/v4_train.py configs/pilot_v4/runs/screen/S256-s0.json [more.json ...] [--skip-done] [--continue-on-error]

Same as scripts/v3_train.py, but the --skip-done check looks in the run's own results root (RunConfig.pilot).
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from looprank.pretrain.train import ROOTS, RunConfig, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--continue-on-error", action="store_true")
    args = ap.parse_args()
    failed = []
    for c in args.configs:
        cfg = RunConfig(**json.loads(Path(c).read_text()))
        summ = ROOTS[cfg.pilot][0] / cfg.stage / cfg.name / "summary.json"
        if args.skip_done and summ.exists() and json.loads(summ.read_text()).get("status") == "COMPLETED":
            print(f"skip {cfg.name} (done)", flush=True)
            continue
        t = time.time()
        print(f"=== {cfg.name} ({c})", flush=True)
        try:
            s = train(cfg, log=lambda m: print(m, flush=True))
            print(f"=== {cfg.name} {s['status']} in {time.time() - t:.0f}s", flush=True)
            if s["status"] != "COMPLETED":
                failed.append(cfg.name)
        except Exception:
            traceback.print_exc()
            failed.append(cfg.name)
            if not args.continue_on_error:
                raise
    if failed:
        print("FAILED:", failed)
        sys.exit(1)


if __name__ == "__main__":
    main()
