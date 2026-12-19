"""Run one or more Pilot v3 training configs sequentially inside ONE GPU allocation (chain).

    scripts/v3_train.py configs/pilot_v3/runs/A4-s0.json [more.json ...] [--skip-done]

A config is a JSON object with RunConfig fields. With --skip-done, runs whose summary.json says COMPLETED are skipped
(so a chain can be resubmitted after a failure without redoing finished work).
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from looprank.pretrain.train import RES3, RunConfig, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--continue-on-error", action="store_true")
    args = ap.parse_args()
    failed = []
    for c in args.configs:
        cfg = RunConfig(**json.loads(Path(c).read_text()))
        summ = RES3 / cfg.stage / cfg.name / "summary.json"
        if args.skip_done and summ.exists() and json.loads(summ.read_text()).get("status") == "COMPLETED":
            print(f"skip {cfg.name} (done)", flush=True)
            continue
        t = time.time()
        print(f"=== {cfg.name} ({c})", flush=True)
        try:
            s = train(cfg, log=lambda m: print(m, flush=True))
            print(f"=== {cfg.name} {s['status']} in {time.time() - t:.0f}s", flush=True)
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
