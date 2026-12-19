"""Pilot v3 data access: packed training windows (seeded permutation) and per-document evaluation windows."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
DATA3 = ROOT / "cache" / "pilot_v3" / "data"
SEQ = 512
_TOKENS = {}


class TrainStream:
    """train3 = one uint16 token stream ([BOS] doc [BOS] doc ...). Window w = tokens [512 w, 512 w + 513).

    Seed s fixes a permutation of all windows; step k uses windows perm[k B : (k + 1) B]. Every architecture trained
    with seed s therefore sees exactly the same batches in the same order (no repetition within one epoch).
    """

    def __init__(self, path=None, seed=0, batch_seqs=128, seq=SEQ, in_memory=True):
        path = Path(path or DATA3 / "train3.u16")
        key = (str(path), path.stat().st_mtime_ns)
        if in_memory:
            if key not in _TOKENS:                      # one copy per process (chains of runs share it)
                _TOKENS.clear()
                _TOKENS[key] = np.fromfile(path, dtype=np.uint16)
            self.tokens = _TOKENS[key]
        else:
            self.tokens = np.memmap(path, dtype=np.uint16, mode="r")
        self.seq, self.B, self.seed = seq, batch_seqs, seed
        self.n_windows = (len(self.tokens) - 1) // seq
        self.perm = np.random.default_rng(np.random.SeedSequence([20261219, 3, int(seed)])).permutation(self.n_windows)
        self.ar = np.arange(seq + 1)

    @property
    def steps_per_epoch(self):
        return self.n_windows // self.B

    def window_ids(self, step):
        e, k = divmod(step, self.steps_per_epoch)
        if e > 0:
            raise RuntimeError(f"step {step} exceeds one epoch ({self.steps_per_epoch} steps); repetition not allowed")
        return self.perm[k * self.B:(k + 1) * self.B]

    def batch(self, step, device="cuda"):
        w = self.window_ids(step)
        x = self.tokens[(w[:, None] * self.seq) + self.ar[None, :]].astype(np.int64)
        t = torch.from_numpy(x)
        if device != "cpu":
            t = t.pin_memory().to(device, non_blocking=True)
        return t[:, :-1], t[:, 1:]


class EvalSet:
    """Documents ([BOS] + tokens) cut into consecutive non-overlapping windows of <= 512 predictions.

    Window j of a document covers tokens [512 j, 512 j + 513) (last one shorter); input = w[:-1], labels = w[1:].
    Padding positions carry label -100. ``doc_of`` maps window -> document index (cluster for the bootstrap).
    """

    def __init__(self, name_or_path, seq=SEQ, max_docs=None):
        p = Path(name_or_path)
        if not p.suffix:
            p = DATA3 / f"{name_or_path}.npz"
        z = np.load(p, allow_pickle=False)
        self.name = p.stem
        toks, offs = z["tokens"], z["offsets"]
        self.doc_ids = z["doc_ids"]
        nd = len(offs) - 1 if max_docs is None else min(max_docs, len(offs) - 1)
        X, Y, D = [], [], []
        for d in range(nd):
            a = toks[offs[d]:offs[d + 1]].astype(np.int64)
            for s in range(0, len(a) - 1, seq):
                w = a[s:s + seq + 1]
                x = np.zeros(seq, np.int64)
                y = np.full(seq, -100, np.int64)
                x[:len(w) - 1] = w[:-1]
                y[:len(w) - 1] = w[1:]
                X.append(x)
                Y.append(y)
                D.append(d)
        self.X, self.Y = torch.from_numpy(np.stack(X)), torch.from_numpy(np.stack(Y))
        self.doc_of = np.asarray(D)
        self.n_docs = nd
        self.ntok_doc = np.bincount(self.doc_of, weights=(self.Y >= 0).sum(1).numpy(), minlength=nd)

    def __len__(self):
        return len(self.X)

    def batches(self, bs=64):
        """Fixed-shape batches (the last one is padded with fully masked rows) => one compiled shape."""
        n = len(self.X)
        for s in range(0, n, bs):
            x, y = self.X[s:s + bs], self.Y[s:s + bs]
            k = len(x)
            if k < bs:
                x = torch.cat([x, torch.zeros(bs - k, x.shape[1], dtype=x.dtype)])
                y = torch.cat([y, torch.full((bs - k, y.shape[1]), -100, dtype=y.dtype)])
            yield s, k, x, y
