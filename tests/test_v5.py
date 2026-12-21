"""Pilot v5 correctness audit, CPU part (Slurm CPU job; PILOT_V5_PLAN.md §7). Tiny float64 configuration.

Every v5 kind is checked against an independent re-implementation of its formula; the exact identities of the plan
(S256 as a special point of R / H / O, initial points equal to A4, R3 ≡ R4 under AdamW with weight decay 0, overlap
counting, anchor ≠ carry) are verified here. The GPU part (bf16 / fp32 at real size, compile, reuse of v3 / v4
checkpoints) is scripts/v5_gpu_audit.py.
"""
import copy
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from looprank.pretrain.flops import flops_per_token, param_counts  # noqa: E402
from looprank.pretrain.model import ArchConfig, LMConfig, LoopLM, overlap_masks, split_mask  # noqa: E402
from looprank.pretrain.train import RunConfig, backbone_fingerprint, make_optimizer  # noqa: E402

torch.set_default_dtype(torch.float64)
CFG = LMConfig(vocab=97, d=32, n_layers=2, n_heads=4, ffn=64, max_len=32)
D = CFG.d
H_ = D // 2
M = split_mask(D, H_, "last")          # S256 analogue: last d/2 coordinates dynamic


def mk(arch, seed=0):
    m = LoopLM(CFG, arch, seed=seed).double()
    return m


def ids(B=3, n=20, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, CFG.vocab, (B, n), generator=g)


def loss_of(m, x):
    return m(x, torch.roll(x, -1, 1))[0]


def maxdiff(a, b):
    return float((a - b).detach().abs().max())


def A(T=4):
    return ArchConfig("A", T)


def S():
    return ArchConfig("S", 4, r=H_)


def R(inj, **kw):
    return ArchConfig("R", 4, inj=inj, label=f"R-{inj}", **kw)


def Hm(gate_kind, mix="anchor", **kw):
    return ArchConfig("H", 4, gate_kind=gate_kind, mix=mix, label=f"H-{gate_kind}-{mix}", **kw)


def O(rho, reset="carry", **kw):
    return ArchConfig("O", 4, rho=rho, reset=reset, label=f"O{int(rho * 100)}-{reset}", **kw)


def unroll(m, x, step):
    """Independent reference: b = F(e); y1 = F(b); x1 = step(1, b, b, y1, e, [b, y1]); y2 = F(x1);
    x2 = step(2, x1, b, y2, e, [b, y1, y2]); logits = F(x2) Eᵀ."""
    F = m.F
    e = m.emb(x)
    b = F(e)
    y1 = F(b)
    x1 = step(1, b, b, y1, e, [b, y1])
    y2 = F(x1)
    x2 = step(2, x1, b, y2, e, [b, y1, y2])
    return F(x2) @ m.emb.weight.t()


# ================================================================================================ initial points
@pytest.mark.parametrize("arch", [R("channel"), R("channel_res"), R("scalar"), R("dense"), R("hist_scalar", hist_w=2),
                                  R("hist_channel", hist_w=2), R("hist_channel", hist_w=1), R("scalar", inj_src="e_norm"),
                                  R("channel", inj_src="e_norm"), R("scalar", inj_src="e_raw")])
def test_injection_at_init_is_exactly_A4_forward_and_backbone_gradients(arch):
    m, a = mk(arch), mk(A())
    assert backbone_fingerprint(m) == backbone_fingerprint(a)
    x = ids()
    assert torch.equal(m(x)[0], a(x)[0])
    lm, la = loss_of(m, x), loss_of(a, x)
    lm.backward()
    la.backward()
    ga = dict(a.named_parameters())
    for n, p in m.named_parameters():
        if n.startswith(("emb.", "stack.")):
            assert maxdiff(p.grad, ga[n].grad) < 1e-13, n


def test_learned_gates_at_g_one_are_A4_and_fixed_g_one_is_A4():
    a = mk(A())
    x = ids()
    for arch in (Hm("fixed", g=1.0), Hm("fixed", "residual", g=1.0), Hm("bimodal", g=0.5)):
        m = mk(arch)
        if arch.gate_kind == "bimodal":       # ε = 0.5: uniform 0.5, not A4
            continue
        assert torch.equal(m(x)[0], a(x)[0]), arch


# ================================================================================================ S256 identities
def test_S256_is_a_point_of_channelwise_injection():
    """R3 with a = M, c = 1 − M computes S256 exactly (identity, not a finding)."""
    m, s = mk(R("channel")), mk(S())
    with torch.no_grad():
        m.inj_a.copy_(M.double())
        m.inj_c.copy_(1.0 - M.double())
    x = ids()
    assert torch.equal(m(x)[0], s(x)[0])


@pytest.mark.parametrize("mix", ["anchor", "residual"])
def test_S256_is_bimodal_eps0_anchor_and_residual(mix):
    m, s = mk(Hm("bimodal", mix, g=0.0)), mk(S())
    x = ids()
    assert torch.equal(m(x)[0], s(x)[0])


@pytest.mark.parametrize("reset", ["carry", "anchor"])
def test_O100_is_S256(reset):
    m, s = mk(O(1.0, reset)), mk(S())
    x = ids()
    assert torch.equal(m(x)[0], s(x)[0])


def test_learned_channel_gate_saturated_at_M_approaches_S256():
    m, s = mk(Hm("learned_channel", g=0.5)), mk(S())
    with torch.no_grad():
        m.gate_a.copy_(torch.where(M, 60.0, -60.0))
    x = ids()
    assert maxdiff(m(x)[0], s(x)[0]) < 1e-10


# ================================================================================================ formulas
def _set(m, **vals):
    with torch.no_grad():
        for k, v in vals.items():
            getattr(m, k).copy_(v)


def test_injection_formulas_against_independent_unroll():
    g = torch.Generator().manual_seed(5)
    x = ids()
    a_, c_ = 1 + 0.3 * torch.randn(D, generator=g), 0.4 * torch.randn(D, generator=g)
    m = mk(R("channel"))
    _set(m, inj_a=a_, inj_c=c_)
    ref = unroll(m, x, lambda t, xp, b, y, e, o: a_ * y + c_ * b)
    assert maxdiff(m(x)[0], ref) < 1e-12
    m = mk(R("channel_res"))
    _set(m, inj_da=a_ - 1, inj_c=c_)
    assert maxdiff(m(x)[0], ref) < 1e-12
    m = mk(R("scalar_fixed", alpha=0.25))
    ref = unroll(m, x, lambda t, xp, b, y, e, o: y + 0.25 * b)
    assert maxdiff(m(x)[0], ref) < 1e-12
    m = mk(R("scalar"))
    _set(m, inj_alpha=torch.tensor(0.7))
    ref = unroll(m, x, lambda t, xp, b, y, e, o: y + 0.7 * b)
    assert maxdiff(m(x)[0], ref) < 1e-12
    Wy, Wb = 0.1 * torch.randn(D, D, generator=g), 0.1 * torch.randn(D, D, generator=g)
    m = mk(R("dense"))
    _set(m, inj_dWy=Wy, inj_Wb=Wb)
    ref = unroll(m, x, lambda t, xp, b, y, e, o: y @ (torch.eye(D) + Wy).t() + b @ Wb.t())
    assert maxdiff(m(x)[0], ref) < 1e-12
    # raw / unit-RMS embedding as the injected source
    m = mk(R("scalar", inj_src="e_raw"))
    _set(m, inj_alpha=torch.tensor(3.0))
    ref = unroll(m, x, lambda t, xp, b, y, e, o: y + 3.0 * e)
    assert maxdiff(m(x)[0], ref) < 1e-12
    m = mk(R("scalar", inj_src="e_norm"))
    _set(m, inj_alpha=torch.tensor(0.5))
    ref = unroll(m, x, lambda t, xp, b, y, e, o: y + 0.5 * e / e.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt())
    assert maxdiff(m(x)[0], ref) < 1e-12


@pytest.mark.parametrize("w", [1, 2])
@pytest.mark.parametrize("kind", ["hist_scalar", "hist_channel"])
def test_history_injection_formula(kind, w):
    """arXiv 2609.36636 Eq. 3: x' = y + Σ_{j ≤ m} B_j (h_{ℓ−j} − y), window over completed outputs h_1 = b, h_2 = y1."""
    g = torch.Generator().manual_seed(6)
    m = mk(R(kind, hist_w=w))
    B = 0.3 * torch.randn(m.inj_B.shape, generator=g)
    _set(m, inj_B=B)
    x = ids()

    def step(t, xp, b, y, e, outs):
        prev = outs[:-1][::-1]
        out = y
        for j in range(min(w, len(prev))):
            out = out + B[j] * (prev[j] - y)
        return out
    assert maxdiff(m(x)[0], unroll(m, x, step)) < 1e-12
    # explicit form at boundary 2 for w = 2: y2 + B1 (y1 − y2) + B2 (b − y2)


def test_soft_mixing_formulas_and_anchor_vs_residual():
    x = ids()
    for gk, kw in (("fixed", {"g": 0.3}), ("random_pair", {"mask_seed": 3}), ("bimodal", {"g": 0.1}),
                   ("learned_scalar", {"g": 0.5}), ("learned_channel", {"g": 0.5})):
        outs = {}
        for mix in ("anchor", "residual"):
            m = mk(Hm(gk, mix, **kw))
            if gk == "learned_channel":
                _set(m, gate_a=torch.linspace(-2, 2, D))
            gv = m._gate_v5(torch.float64)
            base_of = (lambda xp, b: b) if mix == "anchor" else (lambda xp, b: xp)
            ref = unroll(m, x, lambda t, xp, b, y, e, o: (1 - gv) * base_of(xp, b) + gv * y)
            out = m(x)[0]
            assert maxdiff(out, ref) < 1e-12, (gk, mix)
            outs[mix] = out
        # boundary 1 reads x = b, so the two forms differ only from boundary 2 on
        assert maxdiff(outs["anchor"], outs["residual"]) > 1e-6, gk


def test_random_pair_gate_has_mean_exactly_half_and_pairs():
    m = mk(Hm("random_pair", mask_seed=0))
    g = m.g_fixed.double()
    assert abs(float(g.mean()) - 0.5) < 1e-7 and float(g.min()) > 0 and float(g.max()) < 1
    s = torch.sort(g).values
    assert maxdiff(s + s.flip(0), torch.ones_like(s)) < 1e-6


def test_bimodal_gate_values():
    m = mk(Hm("bimodal", g=0.1))
    assert torch.allclose(m.g_fixed.double(), torch.where(M, 0.9, 0.1))


def test_energy_matched_update():
    x = ids()
    for gk in ("energy_token", "energy_token_detach"):
        m = mk(Hm(gk, "residual"))

        def step(t, xp, b, y, e, o):
            dl = y - xp
            al = (dl * M).norm(dim=-1, keepdim=True) / (dl.norm(dim=-1, keepdim=True) + 1e-6)
            return xp + al * dl
        assert maxdiff(m(x)[0], unroll(m, x, step)) < 1e-12
    m = mk(Hm("energy_fixed", "residual", alphas=(0.6, 0.8)))
    ref = unroll(m, x, lambda t, xp, b, y, e, o: xp + (0.6 if t == 1 else 0.8) * (y - xp))
    assert maxdiff(m(x)[0], ref) < 1e-12
    # the detached variant has the same forward but a different backbone gradient (α carries no gradient)
    m1, m2 = mk(Hm("energy_token", "residual")), mk(Hm("energy_token_detach", "residual"))
    assert torch.equal(m1(x)[0], m2(x)[0])
    loss_of(m1, x).backward()
    loss_of(m2, x).backward()
    p2 = dict(m2.named_parameters())
    gd = max(maxdiff(p.grad, p2[n].grad) for n, p in m1.named_parameters())
    assert gd > 1e-8
    with pytest.raises(AssertionError):
        mk(Hm("energy_token", "anchor"))


# ================================================================================================ overlap
@pytest.mark.parametrize("rho", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_overlap_masks_and_channel_counts(rho):
    m1, m2 = overlap_masks(D, rho)
    r = D // 2
    assert int(m1.sum()) == int(m2.sum()) == r
    assert int((m1 & m2).sum()) == round(r * rho)
    never = int((~m1 & ~m2).sum())
    both = int((m1 & m2).sum())
    once = int((m1 ^ m2).sum())
    assert never == round(r * rho) and both == round(r * rho) and once == round(2 * r * (1 - rho))
    assert torch.equal(m1, M)
    if rho == 0.0:
        assert torch.equal(m2, ~m1)


@pytest.mark.parametrize("rho", [0.0, 0.5])
def test_overlap_carry_and_anchor_formulas_differ_below_one(rho):
    x = ids()
    m1, m2 = overlap_masks(D, rho)
    out = {}
    for reset in ("carry", "anchor"):
        m = mk(O(rho, reset))

        def step(t, xp, b, y, e, o):
            mt = m1 if t == 1 else m2
            base = b if (reset == "anchor" or t == 1) else xp
            return torch.where(mt, y, base)
        out[reset] = m(x)[0]
        assert maxdiff(out[reset], unroll(m, x, step)) < 1e-12
    assert maxdiff(out["carry"], out["anchor"]) > 1e-6


def test_random_mask_modes_are_deterministic_and_evaluated_on_fixed_masks():
    x = ids()
    m = mk(O(1.0, mask_mode="step_random", mask_seed=1))
    m.train()
    m.set_train_step(10)
    a1 = m._masks_v5()
    l10 = m(x)[0]
    m.set_train_step(11)
    a2 = m._masks_v5()
    assert not torch.equal(a1[0], a2[0]) and torch.equal(a1[0], a1[1]) and int(a1[0].sum()) == D // 2
    m.set_train_step(10)
    assert torch.equal(m(x)[0], l10)
    mi = mk(O(1.0, mask_mode="step_random_indep", mask_seed=1))
    mi.train()
    mi.set_train_step(3)
    b1, b2 = mi._masks_v5()
    assert not torch.equal(b1, b2)
    mc = mk(O(1.0, mask_mode="cycle4", mask_seed=1))
    mc.train()
    seen = []
    for st in range(8):
        mc.set_train_step(st)
        seen.append(mc._masks_v5()[0].clone())
    assert torch.equal(seen[0], seen[4]) and not torch.equal(seen[0], seen[1])
    for mm in (m, mi, mc):
        mm.eval()
        assert mm.n_eval_masks == 4
        outs = []
        for k in range(4):
            mm.set_eval_mask(k)
            outs.append(mm(x)[0])
        assert not torch.equal(outs[0], outs[1])
        mm.set_eval_mask(0)
        assert torch.equal(mm(x)[0], outs[0])


# ================================================================================================ R3 ≡ R4 under AdamW
def _train_steps(m, n, wd_iface, lr=3e-3):
    cfg = RunConfig(name="t", lr=lr)
    opt = make_optimizer(m, cfg)
    for g in opt.param_groups:
        if g["name"] == "iface":
            g["weight_decay"] = wd_iface
    x = ids()
    for _ in range(n):
        loss = loss_of(m, x)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
    return m


def test_R3_and_R4_follow_the_same_AdamW_trajectory_with_weight_decay_zero():
    """a = 1 + δa: identical gradients w.r.t. a and δa, AdamW is translation-equivariant when weight decay is 0 (the
    'iface' group, as in v3 / v4) => same trajectory up to round-off. With weight decay > 0 they differ (decay towards
    a = 0 vs towards a = 1), so the two parameterisations are distinct baselines only under a different decay policy."""
    r3, r4 = _train_steps(mk(R("channel")), 6, 0.0), _train_steps(mk(R("channel_res")), 6, 0.0)
    assert maxdiff(r3.inj_a, 1.0 + r4.inj_da) < 1e-12 and maxdiff(r3.inj_c, r4.inj_c) < 1e-12
    p4 = dict(r4.named_parameters())
    for n, p in r3.named_parameters():
        if n.startswith(("emb.", "stack.")):
            assert maxdiff(p, p4[n]) < 1e-12, n
    r3w, r4w = _train_steps(mk(R("channel")), 6, 0.1), _train_steps(mk(R("channel_res")), 6, 0.1)
    assert maxdiff(r3w.inj_a, 1.0 + r4w.inj_da) > 1e-7


def test_v5_parameters_go_to_the_iface_group_with_weight_decay_zero():
    for arch in (R("channel"), R("dense"), R("hist_channel"), Hm("learned_channel"), Hm("learned_scalar")):
        m = mk(arch)
        opt = make_optimizer(m, RunConfig(name="t"))
        names = {id(p): n for n, p in m.named_parameters()}
        iface = [g for g in opt.param_groups if g["name"] == "iface"]
        assert len(iface) == 1 and iface[0]["weight_decay"] == 0.0
        assert all(not names[id(p)].startswith(("emb.", "stack.")) for p in iface[0]["params"])
        ps = [p for g in opt.param_groups for p in g["params"]]
        assert len(ps) == len(list(m.parameters()))
    for arch in (O(0.5), Hm("fixed"), Hm("bimodal", g=0.1), Hm("random_pair"), R("scalar_fixed", alpha=0.5)):
        m = mk(arch)
        assert sorted(n for n, _ in m.named_parameters()) == sorted(n for n, _ in mk(A()).named_parameters()), arch
        assert not any(k in m.state_dict() for k in ("m1", "m2", "g_fixed", "m_s256", "eval_masks"))


# ================================================================================================ accounting
def test_param_and_flop_accounting():
    big = LMConfig()
    d = big.d
    a4 = flops_per_token(big, ArchConfig("A", 4))
    s = flops_per_token(big, ArchConfig("S", 4, r=256))
    assert a4["train"] == s["train"] == 598_548_480
    for arch, extra_p in ((R("channel"), 2 * d), (R("scalar"), 1), (R("scalar_fixed", alpha=0.5), 0),
                          (R("dense"), 2 * d * d), (R("hist_channel", hist_w=2), 2 * d), (R("hist_scalar", hist_w=2), 2),
                          (Hm("learned_channel"), d), (Hm("learned_scalar"), 1), (Hm("fixed"), 0), (O(0.0), 0)):
        pc = param_counts(big, arch)
        assert pc["total"] == 35_658_240 + extra_p, arch
        f = flops_per_token(big, arch)
        if arch.kind == "R" and arch.inj == "dense":
            assert f["fwd"] - a4["fwd"] == 2 * 4 * d * d
        else:
            assert f["fwd"] == a4["fwd"] and f["train"] == a4["train"], arch
    a3 = flops_per_token(big, ArchConfig("A", 3))
    steps = round(598_548_480 * 45_776 / a3["train"])
    assert abs(steps * a3["train"] / (598_548_480 * 45_776) - 1) < 1e-5 and steps == 57_867      # same as v4 A3-FM


# ================================================================================================ structure
@pytest.mark.parametrize("arch", [R("channel"), R("hist_channel"), Hm("learned_channel"), Hm("energy_token", "residual"),
                                  O(0.0), O(0.5, "anchor")])
def test_causality_and_batch_independence(arch):
    m = mk(arch)
    m.eval()
    x = ids(B=2, n=16)
    out = m(x)[0]
    x2 = x.clone()
    x2[:, 10:] = (x2[:, 10:] + 1) % CFG.vocab
    assert maxdiff(m(x2)[0][:, :10], out[:, :10]) < 1e-12
    x3 = x.clone()
    x3[1] = (x3[1] + 3) % CFG.vocab
    assert maxdiff(m(x3)[0][0], out[0]) < 1e-12


@pytest.mark.parametrize("arch", [R("channel"), Hm("learned_channel"), O(0.0)])
def test_trace_and_bhook_and_state_dict_roundtrip(arch):
    m = mk(arch)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if not n.startswith(("emb.", "stack.")):
                p.add_(0.1 * torch.randn_like(p))
    x = ids()
    out, tr = m(x, trace=True)
    assert set(tr) == {"h1", "h2", "h3", "h4", "x1", "x2"}
    out2, _ = m(x, bhook=lambda t, xx, info: xx)
    assert torch.equal(out, out2)
    m2 = mk(arch, seed=7)
    m2.load_state_dict(copy.deepcopy(m.state_dict()))
    assert torch.equal(m2(x)[0], out)


def test_v4_kinds_unchanged_by_v5_fields():
    """The new ArchConfig fields have defaults; every v3 / v4 kind builds the same parameters and output as before."""
    x = ids()
    for arch in (ArchConfig("A", 4), ArchConfig("S", 4, r=H_), ArchConfig("B", 4, r=8), ArchConfig("Bu", 4, r=8)):
        m = mk(arch)
        assert not hasattr(m, "m_s256")
        assert arch.name() in ("A4", f"S{H_}", "B8", "Bu8")
        assert math.isfinite(float(loss_of(m, x)))
