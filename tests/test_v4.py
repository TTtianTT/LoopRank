"""Pilot v4 correctness audit, CPU part (Slurm CPU job). PILOT_V4_PLAN.md §2 (Stage 21) and §3.1 (items A–P).

Tiny configuration in float64 => identities hold to round-off. The GPU part (bf16 / fp32 at real size, compile, v3
checkpoints) is scripts/v4_gpu_audit.py.
"""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from looprank.pretrain.analysis4 import per_call_grads, stiefel_tangent  # noqa: E402
from looprank.pretrain.flops import flops_per_token, param_counts  # noqa: E402
from looprank.pretrain.model import ArchConfig, LMConfig, LoopLM, split_mask  # noqa: E402
from looprank.pretrain.train import RunConfig, backbone_fingerprint, make_optimizer  # noqa: E402

torch.set_default_dtype(torch.float64)
CFG = LMConfig(vocab=97, d=32, n_layers=2, n_heads=4, ffn=64, max_len=32)
D = CFG.d


def mk(arch, seed=0, **kw):
    return LoopLM(CFG, arch, seed=seed, **kw).double()


def ids(B=3, n=20, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, CFG.vocab, (B, n), generator=g)


def loss_of(m, x, **kw):
    return m(x, torch.roll(x, -1, 1), **kw)[0]


def grads(m):
    return {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}


def maxdiff(a, b):
    return float((a - b).abs().max())


# ================================================================================================ Stage 21: D2 audit
def unroll(m, x, step):
    """Independent reference for T = 4: b = F(e); y2 = F(b); x2 = step(b, b, y2); y3 = F(x2); x3 = step(x2, b, y3);
    out = F(x3). ``step(x_prev, b, y)`` is the boundary formula under test, written here from scratch."""
    F = m.F
    b = F(m.emb(x))
    y2 = F(b)
    x2 = step(b, b, y2)
    y3 = F(x2)
    x3 = step(x2, b, y3)
    return F(x3) @ m.emb.weight.t()


def P_of(m):
    U = m.U()
    return U @ U.t()


FORMULAS = {
    "B": lambda P: (lambda xp, b, y: b + (y - b) @ P),          # x = b + P(y − b)   (P symmetric)
    "D1": lambda P: (lambda xp, b, y: b + y @ P),               # x = b + P y
    "D2_legacy": lambda P: (lambda xp, b, y: (y - b) @ P),      # x = P(y − b)       (what v3 'D2' computed)
    "D2_correct": lambda P: (lambda xp, b, y: y @ P),           # x = P y            (what PILOT_V3_PLAN.md §4.2 specified)
    "Bu": lambda P: (lambda xp, b, y: xp + (y - xp) @ P),       # x = x + P(y − x)
}
KIND_OF = {"B": "B", "D1": "D1", "D2_legacy": "D2", "D2_correct": "D2c", "Bu": "Bu"}


@pytest.mark.parametrize("label", list(FORMULAS))
def test_S21_each_kind_matches_its_formula(label):
    m = mk(ArchConfig(KIND_OF[label], 4, r=8))
    x = ids()
    ref = unroll(m, x, FORMULAS[label](P_of(m)))
    assert maxdiff(m(x)[0], ref) < 1e-10


def test_S21_v3_D2_is_P_of_y_minus_b_not_P_y():
    """The v3 kind 'D2' computes x = P(y − b) (anchor subtracted in the encoder, not added back), NOT the planned
    x = P y. Confirmed against both formulas; the two differ by far more than round-off."""
    m = mk(ArchConfig("D2", 4, r=8))
    x = ids()
    P = P_of(m)
    out = m(x)[0]
    legacy = unroll(m, x, FORMULAS["D2_legacy"](P))
    planned = unroll(m, x, FORMULAS["D2_correct"](P))
    assert maxdiff(out, legacy) < 1e-10
    assert maxdiff(out, planned) > 1e-3


def test_S21_D2c_differs_from_legacy_and_shares_parameters():
    a = mk(ArchConfig("D2", 4, r=8))
    b = mk(ArchConfig("D2c", 4, r=8))
    assert torch.equal(a.U_raw, b.U_raw) and backbone_fingerprint(a) == backbone_fingerprint(b)
    x = ids()
    assert maxdiff(a(x)[0], b(x)[0]) > 1e-3


# ------------------------------------------------------------------------------------------------ B ≡ Bu
def test_S21_projection_lemma():
    """x = b + P(y − b) with P = UUᵀ, UᵀU = I  =>  (I − P) x = (I − P) b, hence b + P(y' − b) = x + P(y' − x)."""
    g = torch.Generator().manual_seed(3)
    U = torch.linalg.qr(torch.randn(D, 8, generator=g))[0]
    P = U @ U.t()
    b, y, y2 = (torch.randn(5, D, generator=g) for _ in range(3))
    x = b + (y - b) @ P
    I = torch.eye(D)
    assert maxdiff(x @ (I - P), b @ (I - P)) < 1e-12
    assert maxdiff(b + (y2 - b) @ P, x + (y2 - x) @ P) < 1e-12
    # ... and it fails for a non-orthonormal U (P not a projector): the equivalence is a property of the manifold
    V = U * 1.3
    Q = V @ V.t()
    xq = b + (y - b) @ Q
    assert maxdiff(b + (y2 - b) @ Q, xq + (y2 - xq) @ Q) > 1e-3


@pytest.mark.parametrize("r", [1, 8, 16, 31])
def test_S21_Bu_equals_B_forward_every_loop(r):
    mb, mu = mk(ArchConfig("B", 4, r=r)), mk(ArchConfig("Bu", 4, r=r))
    assert torch.equal(mb.U_raw, mu.U_raw)
    x = ids()
    lb, tb = mb(x, trace=True)
    lu, tu = mu(x, trace=True)
    for k in ("h1", "h2", "h3", "h4"):
        assert maxdiff(tb[k], tu[k]) < 1e-12, k
    # v3 path has no x-trace for B; compare the v4-path B trace
    _, tb4 = mb(x, trace=True, bhook=lambda t, s, info: s)
    for k in ("x1", "x2"):
        assert maxdiff(tb4[k], tu[k]) < 1e-12, k
    assert maxdiff(lb, lu) < 1e-12


@pytest.mark.parametrize("r", [8, 16])
def test_S21_Bu_equals_B_gradients_through_QR(r):
    mb, mu = mk(ArchConfig("B", 4, r=r)), mk(ArchConfig("Bu", 4, r=r))
    x = ids()
    loss_of(mb, x).backward()
    loss_of(mu, x).backward()
    gb, gu = grads(mb), grads(mu)
    assert set(gb) == set(gu)
    for k in gb:
        rel = float((gb[k] - gu[k]).norm() / gb[k].norm().clamp_min(1e-30))
        assert rel < 1e-9, (k, rel)
    assert gb["U_raw"].norm() > 0


def test_S21_euclidean_U_gradient_differs_but_tangent_component_agrees():
    """With U as a free leaf (no QR), ∂L/∂U differs between B and Bu (the functions differ off the manifold), but the
    components tangent to the Stiefel manifold at the orthonormal U coincide (the functions agree on the manifold)."""
    out = {}
    U0 = mk(ArchConfig("B", 4, r=8)).U().detach()
    for kind in ("B", "Bu"):
        m = mk(ArchConfig(kind, 4, r=8))
        Uleaf = U0.clone().requires_grad_(True)
        m.U = lambda Uleaf=Uleaf: Uleaf
        loss_of(m, ids()).backward()
        out[kind] = Uleaf.grad.clone()
    gB, gU = out["B"], out["Bu"]
    assert float((gB - gU).norm() / gB.norm()) > 1e-4
    tB, tU = stiefel_tangent(U0, gB), stiefel_tangent(U0, gU)
    assert float((tB - tU).norm() / tB.norm()) < 1e-9


def test_S21_Bu_boundaries():
    x = ids()
    assert torch.equal(mk(ArchConfig("Bu", 4, r=D, identity_U=True))(x)[0], mk(ArchConfig("A", 4))(x)[0])
    assert torch.equal(mk(ArchConfig("Bu", 4, r=0))(x)[0], mk(ArchConfig("A", 2))(x)[0])


def test_S21_v4_path_reproduces_v3_path_exactly():
    """The v4 code path (used when a boundary hook is given) is bit-identical to the v3 path for B / D1 / D2 / A."""
    x = ids()
    ident = lambda t, s, info: s  # noqa: E731
    for arch in (ArchConfig("B", 4, r=8), ArchConfig("D1", 4, r=8), ArchConfig("D2", 4, r=8), ArchConfig("A", 4),
                 ArchConfig("B", 4, r=0), ArchConfig("B", 4, r=8, fixed_U=True)):
        m = mk(arch)
        assert torch.equal(m(x)[0], m(x, bhook=ident)[0]), arch


# ================================================================================================ S (channel split)
def S(r, split="last", **kw):
    return mk(ArchConfig("S", 4, r=r, split=split, **kw))


def test_SA_SB_S_d_equals_A4_forward_and_gradients():
    s, a = S(D), mk(ArchConfig("A", 4))
    x = ids()
    assert torch.equal(s(x)[0], a(x)[0])
    loss_of(s, x).backward()
    loss_of(a, x).backward()
    gs, ga = grads(s), grads(a)
    assert set(gs) == set(ga) and all(torch.equal(gs[k], ga[k]) for k in gs)


def test_SC_SD_S0_equals_A2_forward_and_gradients():
    s, a = S(0), mk(ArchConfig("A", 2))
    x = ids()
    assert torch.equal(s(x)[0], a(x)[0])
    loss_of(s, x).backward()
    loss_of(a, x).backward()
    gs, ga = grads(s), grads(a)
    assert set(gs) == set(ga) and all(torch.equal(gs[k], ga[k]) for k in gs)


def test_S_r0_and_rd_slicing_is_not_python_minus_zero():
    """y[..., -0:] would be the whole tensor; the implementation indexes with d − r and special-cases r ∈ {0, d}."""
    assert int(split_mask(D, 0).sum()) == 0 and int(split_mask(D, D).sum()) == D
    m = S(0)
    x = ids()
    _, tr = m(x, trace=True)
    assert torch.equal(tr["x1"], tr["h1"]) and torch.equal(tr["x2"], tr["h1"])


@pytest.mark.parametrize("r", [8, 16, 24])
def test_SE_S_equals_coordinate_projection_B_and_Bu(r):
    """S_r ≡ B_r and Bu_r with U fixed to the coordinate frame of the dynamic channels (diagonal 0/1 projector)."""
    E = torch.zeros(D, r)
    E[torch.arange(D - r, D), torch.arange(r)] = 1.0
    s = S(r)
    x = ids()
    for kind in ("B", "Bu"):
        m = mk(ArchConfig(kind, 4, r=r, fixed_U=True), U_init=E.numpy())
        assert maxdiff(m.U(), E) < 1e-15
        assert maxdiff(s(x)[0], m(x)[0]) < 1e-12, kind


@pytest.mark.parametrize("split", ["last", "first", "interleave", "perm"])
@pytest.mark.parametrize("r", [8, 16])
def test_SF_masks_and_reference_unrolling(split, r):
    m = S(r, split, split_seed=5)
    mask = m.dyn_mask
    assert int(mask.sum()) == r
    if split == "last":
        assert mask[D - r:].all() and not mask[:D - r].any()
    if split == "first":
        assert mask[:r].all() and not mask[r:].any()
    if split == "interleave" and r == D // 2:
        assert mask[1::2].all() and not mask[0::2].any()
    if split == "perm":
        assert torch.equal(mask, split_mask(D, r, "perm", 5)) and not torch.equal(mask, split_mask(D, r, "perm", 6))
    x = ids()
    ref = unroll(m, x, lambda xp, b, y: torch.where(mask, y, xp))
    assert torch.equal(m(x)[0], ref)


@pytest.mark.parametrize("split", ["last", "interleave"])
def test_SG_SH_static_kept_dynamic_from_current_output(split):
    m = S(16, split)
    mask = m.dyn_mask
    _, tr = m(ids(), trace=True)
    st, dy = ~mask, mask
    assert torch.equal(tr["x1"][..., st], tr["h1"][..., st])       # static channels = first-loop output, unchanged
    assert torch.equal(tr["x2"][..., st], tr["h1"][..., st])
    assert torch.equal(tr["x1"][..., dy], tr["h2"][..., dy])       # dynamic channels = this loop's output
    assert torch.equal(tr["x2"][..., dy], tr["h3"][..., dy])
    # the block DOES rewrite the static channels internally; the boundary discards those updates
    assert maxdiff(tr["h3"][..., st], tr["x2"][..., st]) > 1e-3


def test_SI_all_channels_enter_every_block_and_compute_is_full_width():
    m = S(16)
    x = ids()
    st = ~m.dyn_mask
    for t0 in (1, 2):                    # loops 3 and 4 read the static channels of their input state
        cache = {}

        def hook(t, s, info, t0=t0, cache=cache):
            if t == t0:
                s = s.detach().requires_grad_(True)
                cache[t] = s
            return s
        m.zero_grad(set_to_none=True)
        loss_of(m, x, bhook=hook).backward()
        assert cache[t0].grad[..., st].abs().max() > 1e-8
        assert cache[t0].grad[..., ~st].abs().max() > 1e-8
    a4 = mk(ArchConfig("A", 4))
    assert param_counts(CFG, m.arch)["total"] == param_counts(CFG, a4.arch)["total"]
    assert flops_per_token(CFG, m.arch)["fwd"] == flops_per_token(CFG, a4.arch)["fwd"]
    calls = {"n": 0}
    h = m.stack.blocks[0].register_forward_hook(lambda mod, i, o: calls.__setitem__("n", calls["n"] + 1)
                                                if i[0].shape[-1] == D else None)
    m(x)
    h.remove()
    assert calls["n"] == 4               # every loop runs the full-width block (d channels in, d out)


@pytest.mark.parametrize("split", ["last", "perm"])
def test_SJ_causality_and_batch_independence(split):
    m = S(16, split)
    x = ids()
    x2 = x.clone()
    x2[:, 12:] = (x2[:, 12:] + 5) % CFG.vocab
    a, b = m(x)[0], m(x2)[0]
    assert maxdiff(a[:, :12], b[:, :12]) < 1e-12 and maxdiff(a[:, 12:], b[:, 12:]) > 1e-6
    full = m(x)[0]
    for i in range(x.shape[0]):
        assert maxdiff(m(x[i:i + 1])[0][0], full[i]) < 1e-12


def test_SK_final_loop_is_full_width():
    m = S(16)
    x = ids()
    _, tr = m(x, trace=True)
    ref = m.F(tr["x2"]) @ m.emb.weight.t()
    assert torch.equal(m(x)[0], ref)
    st = ~m.dyn_mask
    assert maxdiff(tr["h4"][..., st], tr["h1"][..., st]) > 1e-3     # the LM head reads freshly computed static channels


def test_SL_optimizer_and_parameters():
    s, a = S(16), mk(ArchConfig("A", 4))
    assert [n for n, _ in s.named_parameters()] == [n for n, _ in a.named_parameters()]
    assert backbone_fingerprint(s) == backbone_fingerprint(a)
    opt = make_optimizer(s, RunConfig(name="t"))
    ps = [p for g in opt.param_groups for p in g["params"]]
    assert len(ps) == len({id(p) for p in ps}) == len(list(s.parameters()))
    assert "dyn_mask" not in s.state_dict()


def test_SM_no_high_dimensional_bypass():
    """Perturbing the static channels of the loop-2 / loop-3 outputs leaves the final output unchanged; perturbing the
    dynamic channels changes it."""
    m = S(16)
    x = ids()
    base = m(x)[0]
    st = (~m.dyn_mask).double()
    orig_F = m.F
    for which, mask, should_change in (("static", st, False), ("dynamic", 1 - st, True)):
        k = {"n": 0}
        g = torch.Generator().manual_seed(7)

        def F(x_, mask=mask, k=k, g=g):
            y = orig_F(x_)
            k["n"] += 1
            if k["n"] in (2, 3):
                y = y + torch.randn(y.shape, generator=g) * 3.0 * mask
            return y
        m.F = F
        out = m(x)[0]
        m.F = orig_F
        if should_change:
            assert maxdiff(out, base) > 1e-3, which
        else:
            assert maxdiff(out, base) < 1e-12, which


def test_SN_checkpoint_resume_is_bitwise_on_cpu():
    torch.set_default_dtype(torch.float32)
    try:
        cfgr = RunConfig(name="t", lr=1e-3)
        x = ids(B=4, n=16, seed=9)
        y = torch.roll(x, -1, 1)

        def make():
            m = LoopLM(CFG, ArchConfig("S", 4, r=16), seed=0).float()
            return m, torch.optim.AdamW(make_optimizer(m, cfgr).param_groups, lr=1e-3)

        def step(m, o):
            loss = m(x, y)[0]
            loss.backward()
            o.step()
            o.zero_grad(set_to_none=True)
            return float(loss)
        m1, o1 = make()
        l1 = [step(m1, o1) for _ in range(6)]
        m2, o2 = make()
        l2 = [step(m2, o2) for _ in range(3)]
        sd = copy.deepcopy({"model": m2.state_dict(), "opt": o2.state_dict()})
        m3, o3 = make()
        m3.load_state_dict(sd["model"])
        o3.load_state_dict(sd["opt"])
        l2 += [step(m3, o3) for _ in range(3)]
        assert l1 == l2
    finally:
        torch.set_default_dtype(torch.float64)


def test_SP_overfit_small_batch():
    torch.manual_seed(0)
    m = S(16)
    x = ids(B=4, n=24, seed=11)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.0)
    for _ in range(300):
        loss = loss_of(m, x)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    assert float(loss) < 0.5


# ------------------------------------------------------------------------------------------------ symmetry
def _permute_params(src: LoopLM, dst: LoopLM, p: torch.Tensor):
    """dst = src with residual channel i of dst taken from channel p[i] of src (exact reparametrisation)."""
    with torch.no_grad():
        dst.emb.weight.copy_(src.emb.weight[:, p])
        for bs, bd in zip(src.stack.blocks, dst.stack.blocks):
            bd.qkv.weight.copy_(bs.qkv.weight[:, p])
            bd.gu.weight.copy_(bs.gu.weight[:, p])
            bd.o.weight.copy_(bs.o.weight[p, :])
            bd.down.weight.copy_(bs.down.weight[p, :])
            bd.n1.weight.copy_(bs.n1.weight[p])
            bd.n2.weight.copy_(bs.n2.weight[p])
        dst.stack.norm.weight.copy_(src.stack.norm.weight[p])


def test_symmetry_channel_choice_is_a_reparametrisation_under_adamw():
    """S16-first with the channel-permuted initialisation of S16-last computes the same function and follows the same
    AdamW trajectory (elementwise optimiser, permutation-equivariant RMSNorm, i.i.d. init) => the choice of WHICH
    coordinates recur is not a separate architecture (up to the random draw of the initialisation)."""
    r = 16
    last, first = S(r, "last"), S(r, "first")
    p = torch.cat([torch.arange(D - r, D), torch.arange(0, D - r)])     # first's channel i <- last's channel p[i]
    _permute_params(last, first, p)
    x = ids()
    assert maxdiff(last(x)[0], first(x)[0]) < 1e-12
    cfgr = RunConfig(name="t", lr=3e-3)
    ol, of = make_optimizer(last, cfgr), make_optimizer(first, cfgr)
    for _ in range(5):
        for m, o in ((last, ol), (first, of)):
            loss = loss_of(m, x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            o.step()
            o.zero_grad(set_to_none=True)
    ref = S(r, "first")
    _permute_params(last, ref, p)
    for (n, a), (_, b) in zip(first.named_parameters(), ref.named_parameters()):
        assert maxdiff(a, b) < 1e-9, n


def test_symmetry_rotation_is_not_preserved_by_adamw():
    """A general rotation of the residual stream (D_r's Haar frame vs S_r's coordinate frame) is an exact symmetry of the
    function at initialisation (norm gains = 1, i.i.d. Gaussian weights are rotation invariant in law) but NOT of AdamW
    training: the per-coordinate preconditioner and the diagonal RMSNorm gains single out the coordinate basis."""
    a = mk(ArchConfig("A", 4))
    b = mk(ArchConfig("A", 4))
    g = torch.Generator().manual_seed(4)
    Q = torch.linalg.qr(torch.randn(D, D, generator=g))[0]
    with torch.no_grad():                                   # b = a with residual stream rotated by Q (norm gains are 1)
        b.emb.weight.copy_(a.emb.weight @ Q)
        for bs, bd in zip(a.stack.blocks, b.stack.blocks):
            bd.qkv.weight.copy_(bs.qkv.weight @ Q)
            bd.gu.weight.copy_(bs.gu.weight @ Q)
            bd.o.weight.copy_(Q.t() @ bs.o.weight)
            bd.down.weight.copy_(Q.t() @ bs.down.weight)
    x = ids()
    assert maxdiff(a(x)[0], b(x)[0]) < 1e-10                # same function at init
    cfgr = RunConfig(name="t", lr=3e-3)
    oa, ob = make_optimizer(a, cfgr), make_optimizer(b, cfgr)
    for _ in range(5):
        for m, o in ((a, oa), (b, ob)):
            loss_of(m, x).backward()
            o.step()
            o.zero_grad(set_to_none=True)
    assert maxdiff(a(x)[0], b(x)[0]) > 1e-4                 # trajectories separate


# ------------------------------------------------------------------------------------------------ per-call gradients
@pytest.mark.parametrize("arch", [ArchConfig("A", 4), ArchConfig("S", 4, r=16), ArchConfig("B", 4, r=8)])
def test_per_call_gradients_sum_to_total(arch):
    m = mk(arch)
    x = ids()
    y = torch.roll(x, -1, 1)
    loss_of(m, x).backward()
    tot = {n[len("stack."):]: p.grad.clone() for n, p in m.named_parameters() if n.startswith("stack.")}
    m.zero_grad(set_to_none=True)
    loss, per = per_call_grads(m, x, y)
    assert len(per) == 4
    for n in tot:
        s = sum(g[n] for g in per)
        assert maxdiff(s, tot[n]) < 1e-10 * max(1.0, float(tot[n].abs().max())), n
    assert all(m_.grad is None for n_, m_ in m.named_parameters() if n_.startswith("stack."))


def test_flops_and_params_new_kinds():
    lm = LMConfig()
    a4 = flops_per_token(lm, ArchConfig("A", 4))
    for kind in ("Bu", "D2c", "D2", "D1", "B"):
        f = flops_per_token(lm, ArchConfig(kind, 4, r=256))
        assert f["fwd"] - a4["fwd"] == 2 * 4 * 512 * 256
        assert param_counts(lm, ArchConfig(kind, 4, r=256))["interface_U"] == 512 * 256
    s = ArchConfig("S", 4, r=256)
    assert flops_per_token(lm, s)["fwd"] == a4["fwd"] and param_counts(lm, s)["total"] == 35_658_240
    assert ArchConfig("S", 4, r=256).name() == "S256" and ArchConfig("S", 4, r=256, split="first").name() == "S256-first"
    assert ArchConfig("D2c", 4, r=64).name() == "D2c-64" and ArchConfig("Bu", 4, r=256).name() == "Bu256"


def test_train_stream_concatenation(tmp_path, monkeypatch):
    from looprank.pretrain import data as D_
    a = np.arange(0, 3000, dtype=np.uint16)
    b = np.arange(3000, 5000, dtype=np.uint16)
    pa, pb = tmp_path / "a.u16", tmp_path / "b.u16"
    a.tofile(pa)
    b.tofile(pb)
    monkeypatch.setitem(D_.TRAIN_FILES, "toy", [pa, pb])
    s = D_.TrainStream(seed=0, batch_seqs=2, seq=16, data="toy", stream_tag=4)
    assert s.n_windows == (5000 - 1) // 16
    w = s.window_ids(0)
    xb, yb = s.batch(0, device="cpu")
    full = np.concatenate([a, b]).astype(np.int64)
    for j, wi in enumerate(w):
        assert np.array_equal(xb[j].numpy(), full[wi * 16: wi * 16 + 16])
    s3 = D_.TrainStream(seed=0, batch_seqs=2, seq=16, data="toy", stream_tag=3)
    assert not np.array_equal(s.perm, s3.perm)
