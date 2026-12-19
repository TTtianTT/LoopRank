"""Pilot v3 correctness audit, CPU part (Slurm CPU job). PILOT_V3_PLAN.md §5, items A–S.

Tiny configuration in float64 => identities hold to round-off. The GPU part (bf16, real size, compile, resume)
is scripts/v3_gpu_audit.py.
"""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as Fn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from looprank.pretrain.data import EvalSet, TrainStream  # noqa: E402
from looprank.pretrain.flops import flops_per_token, param_counts  # noqa: E402
from looprank.pretrain.model import ArchConfig, LMConfig, LoopLM, orth  # noqa: E402
from looprank.pretrain.train import RunConfig, backbone_fingerprint, lr_at, make_optimizer  # noqa: E402

torch.set_default_dtype(torch.float64)
CFG = LMConfig(vocab=97, d=32, n_layers=2, n_heads=4, ffn=64, max_len=32)
ARCHS = {
    "A4": ArchConfig("A", 4), "A2": ArchConfig("A", 2), "A3": ArchConfig("A", 3),
    "B8": ArchConfig("B", 4, r=8), "C8": ArchConfig("C", 4, r=8, gate="token"),
    "C8c": ArchConfig("C", 4, r=8, gate="const"), "C8s": ArchConfig("C", 4, r=8, gate="scale"),
    "D8": ArchConfig("B", 4, r=8, fixed_U=True), "D1": ArchConfig("D1", 4, r=8), "D2": ArchConfig("D2", 4, r=8),
}


def mk(name_or_arch, seed=0, **kw):
    arch = ARCHS[name_or_arch] if isinstance(name_or_arch, str) else name_or_arch
    m = LoopLM(CFG, arch, seed=seed, **kw).double()
    return m


def ids(B=3, n=20, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, CFG.vocab, (B, n), generator=g)


def loss_of(m, x):
    y = torch.roll(x, -1, 1)
    loss, lg, _ = m(x, y)
    return loss


# ------------------------------------------------------------------------------------------------ A, B: causality
def reference_attention_forward(m: LoopLM, x):
    """Model forward with an explicit masked-softmax attention (no SDPA) for architecture A."""
    cfg = m.cfg
    H, hd = cfg.n_heads, cfg.head_dim
    from looprank.pretrain.model import apply_rope

    def block(blk, h):
        B, n, d = h.shape
        q, k, v = blk.qkv(blk.n1(h)).view(B, n, 3, H, hd).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, m.cos[:n], m.sin[:n]), apply_rope(k, m.cos[:n], m.sin[:n])
        s = q @ k.transpose(-1, -2) / hd ** 0.5
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)
        s = s.masked_fill(mask, float("-inf"))
        a = torch.softmax(s, -1) @ v
        h = h + blk.o(a.transpose(1, 2).reshape(B, n, d))
        g, u = blk.gu(blk.n2(h)).chunk(2, -1)
        return h + blk.down(Fn.silu(g) * u)

    h = m.emb(x)
    for _ in range(m.arch.loops):
        for blk in m.stack.blocks:
            h = block(blk, h)
        h = m.stack.norm(h)
    return h @ m.emb.weight.t()


def test_A_causal_mask_matches_explicit_reference():
    m = mk("A4")
    x = ids()
    lg, _ = m(x)
    ref = reference_attention_forward(m, x)
    assert (lg - ref).abs().max() < 1e-10


@pytest.mark.parametrize("name", list(ARCHS))
def test_B_future_tokens_do_not_affect_past(name):
    m = mk(name)
    x = ids()
    x2 = x.clone()
    x2[:, 12:] = (x2[:, 12:] + 5) % CFG.vocab
    a, _ = m(x)
    b, _ = m(x2)
    assert (a[:, :12] - b[:, :12]).abs().max() < 1e-12
    assert (a[:, 12:] - b[:, 12:]).abs().max() > 1e-6


# ------------------------------------------------------------------------------------------------ C: shared parameters
@pytest.mark.parametrize("name", ["A4", "A3", "B8", "C8", "D2"])
def test_C_every_loop_uses_the_same_stack(name):
    m = mk(name)
    calls = {i: 0 for i in range(len(m.stack.blocks))}
    hs = [blk.register_forward_hook(lambda mod, inp, out, i=i: calls.__setitem__(i, calls[i] + 1))
          for i, blk in enumerate(m.stack.blocks)]
    ncalls = []
    h2 = m.stack.register_forward_hook(lambda mod, inp, out: ncalls.append(1))
    m(ids())
    for h in hs + [h2]:
        h.remove()
    T = m.arch.loops
    assert all(c == T for c in calls.values()) and len(ncalls) == T
    ps = list(m.parameters())
    assert len(ps) == len({id(p) for p in ps})
    # exactly one copy of each block parameter: number of stack parameters = n_layers x per-block
    assert sum(p.numel() for p in m.stack.parameters()) == param_counts(CFG, m.arch)["shared_stack"]


# ------------------------------------------------------------------------------------------------ D, E, F: gradients
def capture_loop_outputs(m):
    outs = []

    def hook(mod, inp, out):
        out.retain_grad()
        outs.append(out)

    h = m.stack.register_forward_hook(hook)
    return outs, h


@pytest.mark.parametrize("name", ["A4", "B8", "C8", "D1", "D2"])
def test_D_gradient_reaches_every_loop(name):
    m = mk(name)
    outs, h = capture_loop_outputs(m)
    loss_of(m, ids()).backward()
    h.remove()
    assert len(outs) == 4
    for t, o in enumerate(outs, 1):
        assert o.grad is not None and o.grad.abs().max() > 1e-10, f"loop {t} gets no gradient"
    for n, p in m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and p.grad.abs().max() > 0, n


def fd_check(m, x, inject_at, eps=1e-6, seed=3):
    """Directional derivative of the loss w.r.t. a perturbation added at `inject_at` vs autograd."""
    g = torch.Generator().manual_seed(seed)
    store = {}

    if inject_at == "b":
        orig_F = m.F
        state = {"k": 0}

        def F(x_):
            y = orig_F(x_)
            state["k"] += 1
            if state["k"] == 1:
                y = y + store["delta"]
                store["b"] = y
            return y
        m.F = F

        def run(delta):
            state["k"] = 0
            store["delta"] = delta
            return loss_of(m, x)
        shape = (x.shape[0], x.shape[1], m.cfg.d)
    else:
        def run(delta):
            def hook(t, z, info):
                if t == 1:
                    z = z + delta
                    store["z"] = z
                return z
            y = torch.roll(x, -1, 1)
            return m(x, y, z_hook=hook)[0]
        shape = (x.shape[0], x.shape[1], m.arch.r)
    v = torch.randn(shape, generator=g)
    zero = torch.zeros(shape, requires_grad=True)
    L = run(zero)
    L.backward()
    ga = (zero.grad * v).sum().item()
    with torch.no_grad():
        fd = (run(eps * v) - run(-eps * v)).item() / (2 * eps)
    if inject_at == "b":
        del m.F
    return ga, fd


@pytest.mark.parametrize("name", ["B8", "C8", "D1"])
def test_E_static_anchor_not_detached(name):
    m = mk(name)
    ga, fd = fd_check(m, ids(), "b")
    assert abs(ga) > 1e-6 and abs(ga - fd) < 1e-6 * max(1, abs(fd))


@pytest.mark.parametrize("name", ["B8", "C8", "D1", "D2"])
def test_F_dynamic_state_not_detached(name):
    m = mk(name)
    ga, fd = fd_check(m, ids(), "z")
    assert abs(ga) > 1e-6 and abs(ga - fd) < 1e-6 * max(1, abs(fd))


def test_G_U_trainable_and_D3_frozen():
    m = mk("B8")
    loss_of(m, ids()).backward()
    assert m.U_raw.requires_grad and m.U_raw.grad.abs().max() > 0
    rc = RunConfig(name="t")
    opt = make_optimizer(m, rc)
    assert any(p is m.U_raw for g in opt.param_groups for p in g["params"])
    d = mk("D8")
    loss_of(d, ids()).backward()
    assert not d.U_raw.requires_grad and d.U_raw.grad is None
    opt = make_optimizer(d, rc)
    assert not any(p is d.U_raw for g in opt.param_groups for p in g["params"])


# ------------------------------------------------------------------------------------------------ H, I, J: boundaries
def _grads(m):
    return {n: p.grad.clone() for n, p in m.named_parameters() if n.startswith(("emb.", "stack."))}


def test_H_I_rank_d_identity_equals_standard_4_loops():
    x = ids()
    a4 = mk("A4")
    ex = mk(ArchConfig("B", 4, r=CFG.d, identity_U=True))
    gen = mk(ArchConfig("B", 4, r=CFG.d), U_init=np.eye(CFG.d))
    assert backbone_fingerprint(a4) == backbone_fingerprint(ex) == backbone_fingerprint(gen)
    la, lb, lc = loss_of(a4, x), loss_of(ex, x), loss_of(gen, x)
    assert torch.equal(a4(x)[0], ex(x)[0])                          # exact implementation: bit-identical
    assert (a4(x)[0] - gen(x)[0]).abs().max() < 1e-10               # general path with U = I
    la.backward(), lb.backward(), lc.backward()
    ga, gb, gc = _grads(a4), _grads(ex), _grads(gen)
    assert all(torch.equal(ga[k], gb[k]) for k in ga)
    assert max((ga[k] - gc[k]).abs().max().item() for k in ga) < 1e-9


def test_J_rank_zero_equals_two_loops():
    x = ids()
    a2 = mk("A2")
    b0 = mk(ArchConfig("B", 4, r=0))
    assert torch.equal(a2(x)[0], b0(x)[0])
    loss_of(a2, x).backward()
    loss_of(b0, x).backward()
    ga, gb = _grads(a2), _grads(b0)
    assert all(torch.equal(ga[k], gb[k]) for k in ga)


# ------------------------------------------------------------------------------------------------ K, L: compression
def explicit_unrolled(m: LoopLM, x):
    """Reference: B / C / D1 / D2 for T = 4 written out step by step."""
    F, U = m.F, m.U()
    e = m.emb(x)
    b = F(e)
    h2 = F(b)
    kind = m.arch.kind

    def enc(y):
        return y @ U if kind == "D1" else (y - b) @ U

    def dec(z):
        return z @ U.t() if kind == "D2" else b + z @ U.t()
    u2 = enc(h2)
    if kind == "C":
        z2, _ = m._gate(torch.zeros_like(u2), u2)
    else:
        z2 = u2
    h3 = F(dec(z2))
    u3 = enc(h3)
    if kind == "C":
        z3, _ = m._gate(z2, u3)
    else:
        z3 = u3
    h4 = F(dec(z3))
    return h4 @ m.emb.weight.t()


@pytest.mark.parametrize("name", ["B8", "C8", "C8c", "C8s", "D1", "D2", "D8"])
def test_K_closed_loop_matches_explicit_unrolling(name):
    m = mk(name)
    x = ids()
    assert (m(x)[0] - explicit_unrolled(m, x)).abs().max() < 1e-10


@pytest.mark.parametrize("name", ["B8", "C8", "D1", "D2"])
def test_L_no_high_dimensional_bypass(name):
    """Perturb the outputs of loops 2 and 3 orthogonally to U: the final output must not change."""
    m = mk(name)
    x = ids()
    base = m(x)[0]
    U = m.U()
    P = torch.eye(CFG.d) - U @ U.t()
    orig_F = m.F
    g = torch.Generator().manual_seed(7)
    k = {"n": 0}

    def F(x_):
        y = orig_F(x_)
        k["n"] += 1
        if k["n"] in (2, 3):
            y = y + (torch.randn(y.shape, generator=g) * 3.0) @ P
        return y
    m.F = F
    pert = m(x)[0]
    del m.F
    assert (base - pert).abs().max() < 1e-9
    # sanity: perturbing inside span(U) does change the output
    m.F = lambda x_: (lambda y: y + (torch.randn(y.shape, generator=g) @ U @ U.t()) if k.__setitem__("n", k["n"] + 1) or k["n"] in (2, 3) else y)(orig_F(x_))
    k["n"] = 0
    pert2 = m(x)[0]
    del m.F
    assert (base - pert2).abs().max() > 1e-4


# ------------------------------------------------------------------------------------------------ M: gates
@pytest.mark.parametrize("name", ["C8", "C8c", "C8s"])
def test_M_gate_gradients_and_range(name):
    m = mk(name)
    loss_of(m, ids()).backward()
    for n in ("Wg", "cg", "Ag"):
        if hasattr(m, n):
            assert getattr(m, n).grad.abs().max() > 0, n
    _, tr = m(ids(), trace=True)
    for k in ("g1", "g2"):
        g = tr[k]
        assert torch.isfinite(g).all()
        if m.arch.gate != "scale":
            assert (g > 0).all() and (g < 1).all()
    # extreme inputs stay finite
    with torch.no_grad():
        z = torch.full((2, 3, 8), 1e4)
        out, g = m._gate(z, -z)
        assert torch.isfinite(out).all() and torch.isfinite(g).all()


def test_M_gate_init_not_saturated():
    m = mk("C8")
    _, tr = m(ids(), trace=True)
    g = torch.cat([tr["g1"].flatten(), tr["g2"].flatten()])
    assert 0.3 < g.mean() < 0.7 and ((g < 0.05) | (g > 0.95)).float().mean() < 0.01


# ------------------------------------------------------------------------------------------------ N: data
def test_N_labels_masks_boundaries(tmp_path):
    rng = np.random.default_rng(0)
    docs = [np.concatenate([[1], rng.integers(3, 90, size=L)]).astype(np.uint16) for L in (10, 700, 513, 1)]
    toks = np.concatenate(docs)
    offs = np.concatenate([[0], np.cumsum([len(d) for d in docs])])
    p = tmp_path / "ev.npz"
    np.savez(p, tokens=toks, offsets=offs, doc_ids=np.arange(len(docs)))
    es = EvalSet(str(p))
    # every valid label is the next token of the same document; no window crosses documents
    assert es.ntok_doc.tolist() == [10, 700, 513, 1]
    for w in range(len(es)):
        d = es.doc_of[w]
        x, y = es.X[w], es.Y[w]
        valid = y >= 0
        a = torch.from_numpy(docs[d].astype(np.int64))
        n = int(valid.sum())
        # locate window start inside document
        j = sum(1 for ww in range(w) if es.doc_of[ww] == d)
        assert torch.equal(x[:n], a[512 * j: 512 * j + n]) and torch.equal(y[:n], a[512 * j + 1: 512 * j + n + 1])
        assert (y[n:] == -100).all() and not valid[n:].any()
    # padded batch rows are fully masked
    for s, k, xb, yb in es.batches(bs=4):
        assert (yb[k:] == -100).all()
    # train stream: labels are inputs shifted by one, windows follow the seeded permutation
    sp = tmp_path / "tr.u16"
    stream = rng.integers(0, 90, size=512 * 40 + 1).astype(np.uint16)
    stream.tofile(sp)
    ts = TrainStream(sp, seed=0, batch_seqs=4)
    x, y = ts.batch(0, device="cpu")
    assert torch.equal(x[:, 1:], y[:, :-1])
    w = ts.window_ids(0)
    assert torch.equal(x[0], torch.from_numpy(stream[512 * w[0]: 512 * w[0] + 512].astype(np.int64)))
    ts2 = TrainStream(sp, seed=0, batch_seqs=4)
    assert np.array_equal(ts.perm, ts2.perm)
    ts3 = TrainStream(sp, seed=1, batch_seqs=4)
    assert not np.array_equal(ts.perm, ts3.perm)
    # all windows of one epoch are distinct; asking beyond one epoch is refused
    seen = np.concatenate([ts.window_ids(k) for k in range(ts.steps_per_epoch)])
    assert len(np.unique(seen)) == len(seen)
    with pytest.raises(RuntimeError):
        ts.window_ids(ts.steps_per_epoch)


# ------------------------------------------------------------------------------------------------ O: checkpoint / resume
def _mini_train(m, opt, steps, start, rc, data):
    losses = []
    for s in range(start, start + steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(s, rc)
        loss = loss_of(m, data[s])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), rc.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        m.retract_()
        losses.append(loss.item())
    return losses


@pytest.mark.parametrize("name", ["A4", "C8"])
def test_O_checkpoint_resume_identical(name, tmp_path):
    rc = RunConfig(name="t", lr=3e-3, steps=12, warmup=3)
    data = [ids(seed=100 + s) for s in range(12)]
    m1 = mk(name)
    o1 = make_optimizer(m1, rc)
    full = _mini_train(m1, o1, 12, 0, rc, data)
    m2 = mk(name)
    o2 = make_optimizer(m2, rc)
    first = _mini_train(m2, o2, 6, 0, rc, data)
    torch.save({"model": m2.state_dict(), "opt": o2.state_dict()}, tmp_path / "c.pt")
    m3 = mk(name, seed=99)                    # different init: everything must come from the checkpoint
    o3 = make_optimizer(m3, rc)
    sd = torch.load(tmp_path / "c.pt", weights_only=False)
    m3.load_state_dict(sd["model"])
    o3.load_state_dict(sd["opt"])
    second = _mini_train(m3, o3, 6, 6, rc, data)
    assert first + second == full


# ------------------------------------------------------------------------------------------------ P, Q, R
@pytest.mark.parametrize("name", ["A4", "B8", "C8", "D2"])
def test_P_no_cross_sample_contamination(name):
    m = mk(name)
    x = ids(B=4)
    full = m(x)[0]
    for i in range(4):
        assert (m(x[i:i + 1])[0][0] - full[i]).abs().max() < 1e-10


def test_Q_R_optimizer_and_tied_embedding():
    m = mk("C8")
    rc = RunConfig(name="t")
    opt = make_optimizer(m, rc)
    ps = [p for g in opt.param_groups for p in g["params"]]
    assert len(ps) == len({id(p) for p in ps}) == sum(1 for p in m.parameters() if p.requires_grad)
    assert sum(1 for p in ps if p is m.emb.weight) == 1
    names = {g["name"]: g for g in opt.param_groups}
    assert any(p is m.emb.weight for p in names["decay"]["params"])
    assert all(p.ndim == 1 for p in names["no_decay"]["params"])
    # the tied weight receives input-side AND output-side gradient: grad = grad(input use) + grad(output use)
    x = ids()
    y = torch.roll(x, -1, 1)
    m.zero_grad()
    loss_of(m, x).backward()
    g_full = m.emb.weight.grad.clone()
    W = m.emb.weight
    Wd = W.detach().clone().requires_grad_(True)
    h, _ = m.hidden(x)
    lg = h @ Wd.t()
    Fn.cross_entropy(lg.view(-1, lg.shape[-1]), y.view(-1)).backward()
    g_out = Wd.grad
    m.zero_grad()
    h, _ = m.hidden(x)
    lg = h @ W.detach().t()
    Fn.cross_entropy(lg.view(-1, lg.shape[-1]), y.view(-1)).backward()
    g_in = m.emb.weight.grad
    assert g_out.abs().max() > 0 and g_in.abs().max() > 0
    assert (g_full - (g_in + g_out)).abs().max() < 1e-10


# ------------------------------------------------------------------------------------------------ S: overfit
@pytest.mark.parametrize("name", ["A4", "B8", "C8"])
def test_S_overfit_small_batch(name):
    torch.manual_seed(0)
    m = mk(name).float()
    rc = RunConfig(name="t", lr=1e-2, steps=300, warmup=10, decay_frac=0.0, wd=0.0)
    opt = make_optimizer(m, rc)
    x = ids(B=4, n=32, seed=5)
    for s in range(300):
        for g in opt.param_groups:
            g["lr"] = lr_at(s, rc)
        loss = loss_of(m, x)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        m.retract_()
    assert loss.item() < 0.5, loss.item()


# ------------------------------------------------------------------------------------------------ init, U, accounting
def test_same_seed_same_backbone_across_architectures():
    fps = {n: backbone_fingerprint(mk(n)) for n in ARCHS}
    assert len(set(fps.values())) == 1
    assert backbone_fingerprint(mk("A4", seed=1)) != fps["A4"]
    # interface init does not depend on (or change) the backbone RNG stream, and differs by seed
    assert not torch.equal(mk("B8", seed=0).U_raw, mk("B8", seed=1).U_raw)


def test_U_orthonormal_and_retraction():
    m = mk("B8")
    U = m.U()
    assert (U.t() @ U - torch.eye(8)).abs().max() < 1e-12
    with torch.no_grad():
        m.U_raw.add_(0.1 * torch.randn_like(m.U_raw))
    m.retract_()
    assert (m.U_raw.t() @ m.U_raw - torch.eye(8)).abs().max() < 1e-12
    assert torch.allclose(orth(m.U_raw), m.U_raw, atol=1e-12)


def test_param_and_flop_accounting_main_config():
    lm = LMConfig()
    pc = param_counts(lm, ArchConfig("A", 4))
    assert pc["embedding"] == 16_384_000 and pc["shared_stack"] == 19_274_240 and pc["total"] == 35_658_240
    real = LoopLM(lm, ArchConfig("B", 4, r=64), seed=0)
    assert sum(p.numel() for p in real.parameters()) == param_counts(lm, ArchConfig("B", 4, r=64))["total"]
    realc = LoopLM(lm, ArchConfig("C", 4, r=64, gate="token"), seed=0)
    assert sum(p.numel() for p in realc.parameters()) == param_counts(lm, realc.arch)["total"]
    f4 = flops_per_token(lm, ArchConfig("A", 4))["fwd"]
    f3 = flops_per_token(lm, ArchConfig("A", 3))["fwd"]
    assert abs(f4 - 199_516_160) < 1 and abs(f3 - 157_829_120) < 1


class _Wrap(torch.nn.Module):
    """Stands in for torch.compile's OptimizedModule (which keeps the wrapped module as `_orig_mod`)."""

    def __init__(self, inner):
        super().__init__()
        self._orig_mod = inner

    def forward(self, *a):
        return self._orig_mod(*a)


def test_stack_alias_not_in_state_dict_and_old_checkpoints_load():
    m = mk("B8")
    assert not any(k.startswith("stack_fn") for k in m.state_dict())
    ref = m.state_dict()
    m.stack_fn = _Wrap(m.stack)
    assert not any(k.startswith("stack_fn") for k in m.state_dict())
    assert set(m.state_dict()) == set(ref)
    # old-format checkpoint: duplicate keys under stack_fn._orig_mod.* must be ignored, strict load must succeed
    old = dict(ref)
    old.update({"stack_fn._orig_mod." + k[len("stack."):]: v for k, v in ref.items() if k.startswith("stack.")})
    m2 = mk("B8", seed=5)
    m2.load_state_dict(old)
    x = torch.randint(0, CFG.vocab, (2, 16))
    torch.testing.assert_close(m2(x)[0], m(x)[0], rtol=0, atol=0)
    # gradient still reaches the shared stack through the wrapper
    loss, _, _ = m(x, x)
    loss.backward()
    assert all(p.grad is not None for p in m.stack.parameters())
