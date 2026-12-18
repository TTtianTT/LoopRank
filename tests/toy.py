"""A tiny float64 looped network with the same interface as OuroLoop (entry / body / readout).

body = causal token mixing (masked attention-like averaging, padding keys masked) + tanh MLP + RMSNorm,
with one set of weights shared across loops; readout = linear head. Used for independent tests (J).
"""
import torch


class ToyLoop:
    def __init__(self, d=16, V=11, T=4, seed=0, time_dependent=False):
        g = torch.Generator().manual_seed(seed)
        self.d, self.V, self.T = d, V, T
        self.E = torch.randn(V, d, generator=g, dtype=torch.float64)
        self.Wq = torch.randn(d, d, generator=g, dtype=torch.float64) / d**0.5
        self.Wk = torch.randn(d, d, generator=g, dtype=torch.float64) / d**0.5
        self.Wv = torch.randn(d, d, generator=g, dtype=torch.float64) / d**0.5
        self.W1 = torch.randn(d, 2 * d, generator=g, dtype=torch.float64) / d**0.5
        self.W2 = torch.randn(2 * d, d, generator=g, dtype=torch.float64) / (2 * d) ** 0.5
        self.g = 1 + 0.1 * torch.randn(d, generator=g, dtype=torch.float64)
        self.H = torch.randn(d, V, generator=g, dtype=torch.float64) / d**0.5
        self.time_dependent = time_dependent
        self.dtype = torch.float64
        self.device = torch.device("cpu")
        self.calls = []

    def params(self):
        return [self.E, self.Wq, self.Wk, self.Wv, self.W1, self.W2, self.g, self.H]

    def prepare(self, ids, am):
        n = ids.shape[1]
        causal = torch.tril(torch.ones(n, n, dtype=torch.bool))
        mask = causal.unsqueeze(0) & am.bool().unsqueeze(1)          # [B, q, k]
        return {"h0": self.E[ids], "mask": mask, "valid": None}

    def entry(self, ctx):
        return ctx["h0"]

    def body(self, x, ctx, t):
        self.calls.append(t)
        q, k, v = x @ self.Wq, x @ self.Wk, x @ self.Wv
        s = q @ k.transpose(1, 2) / self.d**0.5
        s = s.masked_fill(~ctx["mask"], float("-inf"))
        a = torch.softmax(s, -1) @ v
        h = x + a
        h = h + torch.tanh(h @ self.W1) @ self.W2
        if self.time_dependent:
            h = h + 0.1 * t
        return self.g * h / torch.sqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)

    def readout(self, h):
        return h @ self.H
