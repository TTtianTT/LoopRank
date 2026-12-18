"""Token-level language-modelling metrics with shifted labels and padding masks, aggregated per document."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch


def _up(x):
    """Upcast half precision to float32; keep float32/float64."""
    return x.float() if x.dtype in (torch.bfloat16, torch.float16) else x


def shift_labels(input_ids: torch.Tensor, attention_mask: torch.Tensor, ignore_mask: torch.Tensor | None = None):
    """Position i predicts token i+1. Returns (labels [B, n], valid [B, n] bool).
    valid[i] = attention_mask[i] & attention_mask[i+1] (& not ignored); the last position is never valid."""
    B, n = input_ids.shape
    labels = torch.zeros_like(input_ids)
    labels[:, :-1] = input_ids[:, 1:]
    am = attention_mask.bool()
    valid = torch.zeros_like(am)
    valid[:, :-1] = am[:, :-1] & am[:, 1:]
    if ignore_mask is not None:
        valid[:, :-1] &= ~ignore_mask[:, 1:].bool()
    return labels, valid


@torch.no_grad()
def ref_stats(logits_full: torch.Tensor):
    """Reference (full-model) log-probabilities and top-5 sets, float32."""
    lp = torch.log_softmax(_up(logits_full), -1)
    top5 = lp.topk(5, dim=-1).indices
    return {"logp": lp, "top1": top5[..., 0], "top5": top5}


@torch.no_grad()
def token_metrics(logits: torch.Tensor, labels: torch.Tensor, valid: torch.Tensor, ref: dict | None):
    """Per-token NLL, KL(full‖comp), top-1 agreement, top-5 overlap (all float32 [B, n]; zero where invalid)."""
    lp = torch.log_softmax(_up(logits), -1)
    nll = -lp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    out = {"nll": nll}
    if ref is not None:
        lpf = ref["logp"]
        out["kl"] = (lpf.exp() * (lpf - lp)).sum(-1).clamp(min=0)
        t5 = lp.topk(5, dim=-1).indices
        out["top1"] = (t5[..., 0] == ref["top1"]).float()
        out["top5"] = (t5.unsqueeze(-1) == ref["top5"].unsqueeze(-2)).any(-1).float().sum(-1) / 5.0
        out["correct"] = (t5[..., 0] == labels).float()
    else:
        out["correct"] = (lp.argmax(-1) == labels).float()
    v = valid.to(nll.dtype)
    return {k: x * v for k, x in out.items()}


class DocAccumulator:
    """Accumulates token sums per (config, document)."""

    def __init__(self):
        self.s = defaultdict(lambda: defaultdict(float))   # (cfg, doc) -> metric -> sum

    def add(self, cfg: str, doc_ids, tm: dict, valid: torch.Tensor):
        n = valid.float().sum(-1).cpu().numpy()
        sums = {k: v.sum(-1).double().cpu().numpy() for k, v in tm.items()}
        for i, d in enumerate(doc_ids):
            rec = self.s[(cfg, d)]
            rec["n_tok"] += float(n[i])
            for k, arr in sums.items():
                rec[k] += float(arr[i])

    def to_frame(self):
        import pandas as pd

        rows = [{"cfg": c, "doc": d, **dict(v)} for (c, d), v in self.s.items()]
        return pd.DataFrame(rows)


def summarize(df):
    """Token-weighted means per config from a per-(cfg, doc) frame."""
    g = df.groupby("cfg").sum(numeric_only=True)
    out = g.copy()
    for k in ("nll", "kl", "top1", "top5", "correct"):
        if k in g:
            out[k] = g[k] / g["n_tok"]
    out["ppl"] = np.exp(out["nll"])
    return out
