"""Debug (GPU): explicit loop at batch size 1 vs official forward vs batched, on a few MC rows.
  scripts/slurm/submit.sh --name dbg-b1 --time 00:10:00 -- scripts/debug_b1.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank import mc as MC  # noqa: E402
from looprank.common import DATA, RES, write_json  # noqa: E402
from looprank.loops import OuroLoop, natural_trajectory  # noqa: E402
from looprank.model_io import load_model  # noqa: E402


@torch.no_grad()
def main():
    model = load_model("ByteDance/Ouro-1.4B")
    lm = OuroLoop(model)
    items = MC.load_mc(DATA / "mc_hellaswag.jsonl.gz", 6, seed=7)
    rows = MC.flatten(items)[:8]
    rec = []
    seqs = [r[2] for r in rows]
    n = max(len(s) for s in seqs)
    ids = torch.zeros((len(seqs), n), dtype=torch.long)
    am = torch.zeros((len(seqs), n), dtype=torch.long)
    for b, s in enumerate(seqs):
        ids[b, :len(s)] = torch.tensor(s)
        am[b, :len(s)] = 1
    ctx = lm.prepare(ids, am)
    batched = lm.readout(natural_trajectory(lm, ctx)[lm.T]).float()
    off_b = model(input_ids=ids.cuda(), attention_mask=am.cuda(), use_cache=False, exit_at_step=lm.T - 1,
                  use_weighted_exit=False).logits.float()
    for b, s in enumerate(seqs):
        x = torch.tensor([s])
        m1 = torch.ones_like(x)
        c1 = lm.prepare(x, m1)
        ours1 = lm.readout(natural_trajectory(lm, c1)[lm.T]).float()[0]
        off1 = model(input_ids=x.cuda(), use_cache=False, exit_at_step=lm.T - 1, use_weighted_exit=False).logits.float()[0]
        off1_dflt = model(input_ids=x.cuda(), use_cache=False).logits.float()[0]
        L = len(s)
        rec.append({"row": b, "len": L, "mask_is_none_b1": c1["mask"] is None, "mask_is_none_batched": ctx["mask"] is None,
                    "ours1_vs_off1": float((ours1 - off1).abs().max()),
                    "ours1_vs_batched": float((ours1 - batched[b, :L]).abs().max()),
                    "off1_vs_batched": float((off1 - batched[b, :L]).abs().max()),
                    "offb_vs_batched": float((off_b[b, :L] - batched[b, :L]).abs().max()),
                    "off1_default_call_vs_off1": float((off1_dflt - off1).abs().max())})
        print(rec[-1], flush=True)
    write_json(RES / "explore" / "debug_b1.json", rec)


if __name__ == "__main__":
    main()
