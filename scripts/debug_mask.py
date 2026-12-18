"""Debug (GPU): is the mask-free (SDPA is_causal) path of the explicit runner causal, and how large is its numeric
difference from the explicit-mask path (which the official B=1 forward uses)?
  scripts/slurm/submit.sh --name dbg-mask --time 00:10:00 -- scripts/debug_mask.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank.common import DATA, RES, write_json  # noqa: E402
from looprank.data import SeqSet, batches  # noqa: E402
from looprank.loops import OuroLoop, natural_trajectory  # noqa: E402
from looprank.metrics import shift_labels  # noqa: E402
from looprank.model_io import load_model  # noqa: E402


def explicit_mask(ctx, n, device):
    m = torch.tril(torch.ones(n, n, dtype=torch.bool, device=device))
    return m[None, None].expand(ctx["h0"].shape[0], 1, n, n)


@torch.no_grad()
def main():
    model = load_model("ByteDance/Ouro-1.4B")
    lm = OuroLoop(model)
    ss = SeqSet.load(DATA / "wt_dev.npz")
    rec = {}
    _, ids, am = next(batches(ss, 4))       # longest rows: all full length -> no padding -> mask None
    ids1, am1 = ids[:1], am[:1]
    ctx = lm.prepare(ids1, am1)
    rec["mask_none_b1"] = ctx["mask"] is None
    la = lm.readout(natural_trajectory(lm, ctx)[lm.T]).float()
    ids2 = ids1.clone()
    p = 300
    ids2[0, p] = (ids2[0, p] + 17) % model.config.vocab_size
    lb = lm.readout(natural_trajectory(lm, lm.prepare(ids2, am1))[lm.T]).float()
    rec["causal_none_path_max_diff_before_p"] = float((la[0, :p] - lb[0, :p]).abs().max())
    rec["causal_none_path_max_diff_from_p"] = float((la[0, p:] - lb[0, p:]).abs().max())
    ctxm = lm.prepare(ids1, am1)
    ctxm["mask"] = explicit_mask(ctxm, ids1.shape[1], lm.device)
    lm_mask = lm.readout(natural_trajectory(lm, ctxm)[lm.T]).float()
    off = model(input_ids=ids1.cuda(), use_cache=False, exit_at_step=lm.T - 1, use_weighted_exit=False).logits.float()
    rec["explicit_mask_vs_official_b1"] = float((lm_mask - off).abs().max())
    rec["none_vs_official_b1"] = float((la - off).abs().max())
    labels, valid = shift_labels(ids1.cuda(), am1.cuda())

    def nll(lg):
        lp = torch.log_softmax(lg, -1)
        return float((-lp.gather(-1, labels.unsqueeze(-1)).squeeze(-1) * valid).sum() / valid.sum())
    rec["nll_none_path"] = nll(la)
    rec["nll_explicit_mask"] = nll(lm_mask)
    rec["nll_official"] = nll(off)
    # batch of 4 without padding: mask None? and equality with official at B=4
    ctx4 = lm.prepare(ids, am)
    rec["mask_none_b4"] = ctx4["mask"] is None
    l4 = lm.readout(natural_trajectory(lm, ctx4)[lm.T]).float()
    off4 = model(input_ids=ids.cuda(), attention_mask=am.cuda(), use_cache=False, exit_at_step=lm.T - 1,
                 use_weighted_exit=False).logits.float()
    rec["b4_ours_vs_official"] = float((l4 - off4).abs().max())
    rec["b4_row0_vs_b1_none"] = float((l4[0] - la[0]).abs().max())
    print(rec)
    write_json(RES / "explore" / "debug_mask.json", rec)


if __name__ == "__main__":
    main()
