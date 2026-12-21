"""CPU check: the joint block-separable probe solver (fit_probe_blocks, used for P6) gives the same test predictions
as fitting every block separately with fit_probe (the solver used for P1-P5)."""
import os
import sys
from pathlib import Path

import numpy as np
import torch

os.environ["V5_MECH_DEVICE"] = "cpu"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v5_mechanism as M  # noqa: E402


def test_blocks_equal_separate():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    N, k = 2400, 48
    F = torch.randn(N, k, dtype=torch.float64).half()
    y = np.zeros(N, np.int64)
    blocks = []
    for q in range(6):
        idx = rng.permutation(np.arange(q * 400, (q + 1) * 400))
        w = rng.normal(size=k)
        logit = F[idx].double().numpy() @ w / np.sqrt(k) * 3 + rng.normal(size=len(idx))
        y[idx] = (logit > 0).astype(np.int64)
        blocks.append({"tr": idx[:240], "dv": idx[240:300], "te": idx[300:], "y": y})
    joint = M.fit_probe_blocks(F, blocks)
    agree = []
    for b, pj in zip(blocks, joint):
        yt = torch.as_tensor(y)
        r = M.fit_probe(F, yt[b["tr"]], yt[b["dv"]], torch.as_tensor(b["tr"]), torch.as_tensor(b["dv"]),
                        torch.as_tensor(b["te"]), 2)
        agree.append((r["pred"] == pj).mean())
        acc_sep, acc_joint = (r["pred"] == y[b["te"]]).mean(), (pj == y[b["te"]]).mean()
        assert abs(acc_sep - acc_joint) <= 0.03, (acc_sep, acc_joint)
    assert np.mean(agree) >= 0.97, agree
