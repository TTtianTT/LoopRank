"""MC scorer smoke test (GPU): BASE|full and BASE|static only (no candidate configuration is scored, so nothing
is selected on benchmark data). Checks (1) our batched/padded scorer == one-sequence-at-a-time scoring,
(2) the official HF forward gives the same continuation log-likelihoods for full, (3) timing for budgeting.
  scripts/slurm/submit.sh --name mc-smoke --time 00:15:00 -- scripts/mc_smoke.py --n 40
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank import mc as MC  # noqa: E402
from looprank.common import DATA, RES, job_info, write_json  # noqa: E402
from looprank.loops import OuroLoop, Policy  # noqa: E402
from looprank.model_io import load_model  # noqa: E402


@torch.no_grad()
def official_ll(model, rows):
    out = []
    for (_, _, ids, cs, cl, _) in rows:
        x = torch.tensor([ids], device=model.device)
        lp = torch.log_softmax(model(input_ids=x, use_cache=False).logits[0].float(), -1)
        out.append(float(sum(lp[q - 1, ids[q]] for q in range(cs, cs + cl))))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    model = load_model("ByteDance/Ouro-1.4B")
    lm = OuroLoop(model)
    pols = [Policy("BASE|full"), Policy("BASE|static", static_only=True)]
    rec = {}
    for task in ("hellaswag", "piqa", "arc_easy"):
        items = MC.load_mc(DATA / f"mc_{task}.jsonl.gz", a.n, seed=7)
        t0 = time.time()
        ll, rows = MC.score(lm, items, pols)
        dt = time.time() - t0
        ll1, _ = MC.score(lm, items, pols, batch_tokens=1)          # one sequence per batch
        off = official_ll(model, rows)
        accs = {p.name: [float(x.mean()) for x in MC.accuracy(items, rows, ll[p.name])] for p in pols}
        ntok = sum(len(r[2]) for r in rows)
        rec[task] = {"n_items": len(items), "n_rows": len(rows), "tokens": ntok, "seconds_2pol": dt,
                     "max_abs_batched_vs_single_full": float(np.abs(ll["BASE|full"] - ll1["BASE|full"]).max()),
                     "max_abs_batched_vs_single_static": float(np.abs(ll["BASE|static"] - ll1["BASE|static"]).max()),
                     "max_abs_ours_vs_official_full": float(np.abs(ll["BASE|full"] - off).max()),
                     "acc_acc_norm": accs}
        print(task, rec[task], flush=True)
    write_json(RES / "explore" / "mc_smoke.json", rec)
    job_info({"script": "mc_smoke"})


if __name__ == "__main__":
    main()
