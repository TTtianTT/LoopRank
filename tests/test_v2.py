"""Pilot v2 unit tests (Slurm CPU job). Toy looped network in float64 => identities hold to ~1e-12."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from looprank import linalg as LA  # noqa: E402
from looprank.data import SeqSet  # noqa: E402
from looprank.geometry import GeoTransition, MaskedTransition, MatchedTransition, decompose, identity_checks  # noqa: E402
from looprank.interfaces import IfaceSpec, Interface, IfaceTransition, build_interface  # noqa: E402
from looprank.loops import Policy, Transition, natural_trajectory, run_policy  # noqa: E402
from looprank.metrics import shift_labels  # noqa: E402
from looprank.trainer import Run, Stream, kl_mean, train  # noqa: E402
from looprank.traj import natural_with_pre, trace  # noqa: E402
from toy import ToyLoop  # noqa: E402

D = 16


def _setup(B=3, n=7, seed=0):
    lm = ToyLoop(d=D, seed=seed)
    g = torch.Generator().manual_seed(seed + 1)
    ids = torch.randint(0, lm.V, (B, n), generator=g)
    am = torch.ones(B, n, dtype=torch.long)
    ctx = lm.prepare(ids, am)
    return lm, ids, am, ctx, natural_trajectory(lm, ctx)


def _U(r, seed=0, d=D):
    return LA.haar_orthogonal(d, seed, dtype=torch.float64)[:, :r]


def _final(lm, ctx, traj, pol):
    return lm.readout(run_policy(lm, ctx, traj, pol)[0])


# ------------------------------------------------------------------------------------------ Stage 8 geometry
def test_projection_decomposition_identities():
    lm, ids, am, ctx, traj = _setup()
    X, Y = traj[1], traj[2]
    for r in (1, 4, 8, 15):
        U = _U(r, seed=r)
        D_, PD, a, E = decompose(X, Y, U)
        assert ((E * D_).sum(-1)).abs().max() < 1e-10                          # ε ⟂ δ
        lhs = (E * E).sum(-1)
        rhs = (a * (1 - a)).squeeze(-1) * (D_ * D_).sum(-1)
        assert (lhs - rhs).abs().max() < 1e-10                                # ‖ε‖² = a(1−a)‖δ‖²
        assert (a * D_ + E - PD).abs().max() < 1e-12                          # Pδ = aδ + ε
        assert ((a >= -1e-12) & (a <= 1 + 1e-12)).all()
        ic = identity_checks(X, Y, U)
        assert ic["fp64"]["max_abs_cos_eps_delta"] < 1e-10


def test_haar_expected_energy_fraction():
    """E[a] = r/d for Haar-random projections of a fixed vector (Monte Carlo over Haar draws)."""
    d, r = 32, 8
    v = torch.randn(d, dtype=torch.float64)
    a = []
    for s in range(400):
        U = LA.haar_orthogonal(d, 1000 + s, dtype=torch.float64)[:, :r]
        a.append(float((v @ U).square().sum() / v.square().sum()))
    a = np.array(a)
    assert abs(a.mean() - r / d) < 0.02
    var_th = (r / d) * (1 - r / d) * 2 / (d + 2)          # Beta(r/2, (d−r)/2)
    assert abs(a.var() - var_th) / var_th < 0.3


def test_geo_conditions_definitions():
    lm, ids, am, ctx, traj = _setup()
    X, Y = traj[1], traj[2]
    U = _U(5, seed=3)
    D_, PD, a, E = decompose(X, Y, U)
    out = {c: GeoTransition(c, U=U, seed=7)(X, Y, {})[0] for c in ("G0", "G1", "G2", "G3", "G4", "G5", "G5r", "G6",
                                                                   "G7", "G8", "G9")}
    assert torch.equal(out["G0"], Y) and torch.equal(out["G1"], X)
    assert (out["G2"] - (X + PD)).abs().max() < 1e-12
    assert (out["G3"] + out["G4"] - X - out["G2"]).abs().max() < 1e-12      # G3 + G4 reconstruct G2
    assert (out["G6"] - (Y + E)).abs().max() < 1e-12
    assert (out["G8"] - (X + a * D_ - E)).abs().max() < 1e-12
    n = lambda t: t.norm(dim=-1)  # noqa: E731
    assert (n(out["G7"] - X) - n(PD)).abs().max() < 1e-10                    # norm-matched scalar
    assert (n(out["G9"] - X) - n(D_)).abs().max() < 1e-10                    # norm-restored projection
    for c in ("G5", "G5r"):
        eta = out[c] - X - a * D_
        assert ((eta * D_).sum(-1)).abs().max() < 1e-10                       # η ⟂ δ
        assert (n(eta) - n(E)).abs().max() < 1e-10                            # ‖η‖ = ‖ε‖
    # G5r also matches the radial component on x⊥
    Dh = D_ / n(D_).unsqueeze(-1)
    xp = X - (X * Dh).sum(-1, keepdim=True) * Dh
    xh = xp / n(xp).unsqueeze(-1)
    eta = out["G5r"] - X - a * D_
    assert ((eta * xh).sum(-1) - (E * xh).sum(-1)).abs().max() < 1e-10
    # r = 0 -> zero update; r = d -> identity
    assert (GeoTransition("G2", U=_U(0))(X, Y, {})[0] - X).abs().max() < 1e-12
    assert (GeoTransition("G2", U=_U(D))(X, Y, {})[0] - Y).abs().max() < 1e-10


def test_grid_and_matched_controls():
    lm, ids, am, ctx, traj = _setup()
    X, Y = traj[1], traj[2]
    D_ = Y - X
    n = lambda t: t.norm(dim=-1)  # noqa: E731
    new, _ = GeoTransition("grid", alpha=0.5, beta=0.25, seed=1)(X, Y, {})
    eta = new - X - 0.5 * D_
    assert ((eta * D_).sum(-1)).abs().max() < 1e-10 and (n(eta) - 0.25 * n(D_)).abs().max() < 1e-10
    inner = Transition("bottleneck", U=_U(4, seed=9))
    aux = {"b": traj[1]}
    m, _ = inner(X, Y, aux)
    gm, _ = MatchedTransition("GM", inner=inner, seed=3)(X, Y, aux)
    par = lambda z: ((z - X) * D_).sum(-1) / (D_ * D_).sum(-1)  # noqa: E731
    orth = lambda z: n((z - X) - par(z).unsqueeze(-1) * D_)  # noqa: E731
    assert (par(gm) - par(m)).abs().max() < 1e-10 and (orth(gm) - orth(m)).abs().max() < 1e-10
    nm, _ = MatchedTransition("NM", inner=inner, seed=3)(X, Y, aux)
    assert (n(nm - Y) - n(m - Y)).abs().max() < 1e-10
    # same seed -> same draw (paired); different seed -> different draw
    a1 = MatchedTransition("BETA", beta=0.3, seed=5)(X, Y, aux)[0]
    a2 = MatchedTransition("BETA", beta=0.3, seed=5)(X, Y, aux)[0]
    a3 = MatchedTransition("BETA", beta=0.3, seed=6)(X, Y, aux)[0]
    assert torch.equal(a1, a2) and (a1 - a3).abs().max() > 1e-6


def test_masked_transition():
    lm, ids, am, ctx, traj = _setup(B=2, n=5)
    X, Y = traj[1], traj[2]
    mt = MaskedTransition(Transition("zero"))
    mt.mask = torch.tensor([[1, 1, 0, 0, 0], [0, 0, 0, 1, 1]], dtype=torch.bool)
    new, _ = mt(X, Y, {})
    assert torch.equal(new[0, :2], X[0, :2]) and torch.equal(new[0, 2:], Y[0, 2:])
    assert torch.equal(new[1, 3:], X[1, 3:]) and torch.equal(new[1, :3], Y[1, :3])


# ------------------------------------------------------------------------------------------ Stage 11 interfaces
def _iface(fam, r, U, **kw):
    return Interface(IfaceSpec(fam, r, d=D, **kw), U, dtype=torch.float64)


def test_m1_interface_equals_v1_bottleneck():
    lm, ids, am, ctx, traj = _setup()
    U = _U(4, seed=2)
    f = _iface("M1", 4, U)
    a = _final(lm, ctx, traj, Policy("m1", {k: IfaceTransition(f, k) for k in (1, 2)}))
    b = _final(lm, ctx, traj, Policy("v1", {k: Transition("bottleneck", U=U) for k in (1, 2)}))
    assert (a - b).abs().max() < 1e-10


def test_untied_init_equals_m1_and_function_class():
    lm, ids, am, ctx, traj = _setup()
    U = _U(4, seed=2)
    outs = {}
    for fam in ("M1", "M2g", "M2d", "M3a", "M3", "M4", "M5", "M6"):
        f = _iface(fam, 4, U)
        outs[fam] = _final(lm, ctx, traj, Policy(fam, {k: IfaceTransition(f, k) for k in (1, 2)}))
    for fam, o in outs.items():
        assert (o - outs["M1"]).abs().max() < 1e-10, fam
    # M3 == raw untied pair z = Vᵀ v, x = b + W z with W = Q_w M, V = Q_v
    f = _iface("M3", 4, U)
    with torch.no_grad():
        f.frames["W"].copy_(torch.randn(D, 4, dtype=torch.float64))
        f.frames["V"].copy_(torch.randn(D, 4, dtype=torch.float64))
        f.cores["M"].copy_(torch.randn(4, 4, dtype=torch.float64))
    v = torch.randn(2, 3, D, dtype=torch.float64)
    rec, z = f(v, 1)
    W = f.Q("W") @ f.cores["M"]
    V = f.Q("V")
    assert (rec - (v @ V) @ W.T).abs().max() < 1e-10 and (z - v @ V).abs().max() < 1e-12
    # rank-0-core / zero init of a random untied interface reproduces static-only
    g = build_interface(IfaceSpec("M3", 4, d=D), "rand", rand_seed=1, device="cpu").double()
    st = _final(lm, ctx, traj, Policy("st", static_only=True))
    o = _final(lm, ctx, traj, Policy("r", {k: IfaceTransition(g, k) for k in (1, 2)}))
    assert (o - st).abs().max() < 1e-10


def test_interface_bottleneck_information_flow():
    """Output depends on the loop outputs only through b and z: perturbations of y in ker(Q_vᵀ) are erased."""
    lm, ids, am, ctx, traj = _setup()
    f = _iface("M3", 4, _U(4, seed=2))
    with torch.no_grad():
        f.frames["W"].copy_(torch.randn(D, 4, dtype=torch.float64))
        f.frames["V"].copy_(torch.randn(D, 4, dtype=torch.float64))
    pol = Policy("m3", {k: IfaceTransition(f, k) for k in (1, 2)})
    o1 = _final(lm, ctx, traj, pol)
    Qv = f.Q("V")
    tp = list(traj)
    tp[2] = traj[2] + torch.randn_like(traj[2]) @ (torch.eye(D, dtype=torch.float64) - Qv @ Qv.T)
    assert (_final(lm, ctx, tp, pol) - o1).abs().max() < 1e-10


def test_interface_stats_small_matrix_equal_dense():
    f = _iface("M3", 4, _U(4, seed=2))
    with torch.no_grad():
        f.frames["W"].copy_(torch.randn(D, 4, dtype=torch.float64))
        f.frames["V"].copy_(torch.randn(D, 4, dtype=torch.float64))
        f.cores["M"].copy_(torch.randn(4, 4, dtype=torch.float64))
    st = f.stats()[1]
    A = f.Q("W") @ f.cores["M"] @ f.Q("V").T
    sv = torch.linalg.svdvals(A)
    assert abs(st["sv_max"] - float(sv[0])) < 1e-10
    assert abs(st["rel_nonsymmetry"] - float((A - A.T).norm() / A.norm())) < 1e-10
    cos = torch.linalg.svdvals(f.Q("W").T @ f.Q("V"))
    assert abs(st["enc_dec_cos_mean"] - float(cos.mean())) < 1e-10
    assert _iface("M1", 4, _U(4)).stats()[1]["rel_nonsymmetry"] < 1e-10


def test_theoretical_dof():
    d = D
    for r in (1, 3, d):
        assert Interface(IfaceSpec("M1", r, d=d), _U(r)).theoretical_dof() == r * (d - r)
        assert Interface(IfaceSpec("M3", r, d=d), _U(r)).theoretical_dof() == 2 * d * r - r * r
    assert Interface(IfaceSpec("M3", d, d=d), _U(d)).theoretical_dof() == d * d     # all d×d matrices
    f = Interface(IfaceSpec("M3", 4, d=d), _U(4))
    assert f.n_trainable() == 2 * d * 4 + 16


def test_gate_init_identity():
    lm, ids, am, ctx, traj = _setup()
    U = _U(4, seed=2)
    base = _final(lm, ctx, traj, Policy("m3", {k: IfaceTransition(_iface("M3", 4, U), k) for k in (1, 2)}))
    for g in ("const", "loop", "tok"):
        o = _final(lm, ctx, traj, Policy(g, {k: IfaceTransition(_iface("M3", 4, U, gate=g), k) for k in (1, 2)}))
        assert (o - base).abs().max() < 1e-10, g


# ------------------------------------------------------------------------------------------ trainer
def _toy_set(N=12, n=7, V=11, seed=0, name="toy"):
    g = np.random.default_rng(seed)
    ids = g.integers(0, V, size=(N, n)).astype(np.int32)
    return SeqSet(name, ids, np.full(N, n, np.int32), np.array([f"d{i}" for i in range(N)]), np.zeros(N, np.int32))


def test_grouped_training_equals_separate_and_only_interfaces_change():
    torch.manual_seed(0)
    before = None
    res = {}
    for group in (1, 3):
        lm = ToyLoop(d=D, seed=0)
        if before is None:
            before = [p.clone() for p in lm.params()]
        ss, es = _toy_set(seed=1), _toy_set(N=4, seed=2, name="es")
        streams = {"A": Stream("A", ss, 0, 4), "B": Stream("B", ss, 1, 4)}
        runs = [Run("m1", _iface("M1", 3, _U(3, 1)), "A", 6, lr_frame=1e-2),
                Run("m3", _iface("M3", 3, _U(3, 1)), "A", 6, lr_frame=1e-2, lr_core=1e-2),
                Run("m2d", _iface("M2d", 3, _U(3, 1)), "B", 4, lr_frame=1e-2, lr_core=1e-2)]
        recs, job, bests = train(lm, streams, runs, es, eval_every=2, patience=99, group=group, es_bs=4, log=lambda *a: None)
        res[group] = recs
        for a, b in zip(before, lm.params()):
            assert torch.equal(a, b)
    for name in ("m1", "m3", "m2d"):
        for c1, c3 in zip(res[1][name]["curve"], res[3][name]["curve"]):
            assert abs(c1["es_kl"] - c3["es_kl"]) < 1e-10
            if c1["train_kl"] is not None:
                assert abs(c1["train_kl"] - c3["train_kl"]) < 1e-10
    assert res[1]["m2d"]["steps_run"] == 4 and res[1]["m1"]["steps_run"] == 6
    assert res[1]["m1"]["curve"][-1]["es_kl"] < res[1]["m1"]["curve"][0]["es_kl"]


def test_paired_streams_identical_batches():
    ss = _toy_set(N=10)
    a, b = Stream("A", ss, 3, 4), Stream("A2", ss, 3, 4)
    for _ in range(5):
        assert np.array_equal(a.next()[0], b.next()[0])
    a2, c = Stream("A", ss, 3, 4), Stream("C", ss, 4, 4)
    assert any(not np.array_equal(a2.next()[0], c.next()[0]) for _ in range(3))


# ------------------------------------------------------------------------------------------ trajectory tracer
def test_trace_closed_matches_run_policy_and_inject_mode():
    lm, ids, am, ctx, traj = _setup()
    ctx["valid"] = am.bool()
    post, pre = natural_with_pre(lm, ctx)
    U = _U(4, seed=4)
    pol = Policy("bn", {k: Transition("bottleneck", U=U) for k in (1, 2)})
    h, st = trace(lm, ctx, post, pre, pol, mode="closed")
    h2, _ = run_policy(lm, ctx, traj, pol)
    assert (h - h2).abs().max() < 1e-12
    hb1, stb1 = trace(lm, ctx, post, pre, Policy("b1", {1: Transition("bottleneck", U=U)}))
    assert stb1["post_t2_err"] > 0 and "out_t3_err" in stb1
    hi, sti = trace(lm, ctx, post, pre, pol, mode="inject2")
    assert (hi - h).abs().max() > 1e-8                       # open-loop injection differs from closed loop
    # zero update at b1: h'_3 = F(h1) = h2 exactly, so the loop-3 output error equals ‖h2 − h3‖
    hz, stz = trace(lm, ctx, post, pre, Policy("z", {1: Transition("zero")}))
    e = float((post[2] - post[3]).norm(dim=-1).sum())
    assert abs(stz["out_t3_err"] - e) < 1e-9


def test_stream_skip_equals_drawing():
    from looprank.data import SeqSet
    from looprank.trainer import Stream

    rng = np.random.default_rng(0)
    n, L = 37, 9
    ss = SeqSet("toy_stream", rng.integers(1, 50, (n, L)), np.full(n, L), np.array([f"d{i}" for i in range(n)]), np.zeros(n, int))
    a, b = Stream("A", ss, 3, 4), Stream("A", ss, 3, 4)
    for _ in range(23):
        a.next()
    b.skip(23)
    for _ in range(15):
        sa, ia, _ = a.next()
        sb, ib, _ = b.next()
        assert np.array_equal(sa, sb) and torch.equal(ia, ib)
    assert a.seen == b.seen and a.steps == b.steps
