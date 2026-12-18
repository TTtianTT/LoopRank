"""Unit tests (run through a Slurm CPU job). Toy looped network in float64 => exact identities to ~1e-12."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from looprank import linalg as LA  # noqa: E402
from looprank import stats as ST  # noqa: E402
from looprank.functional import (LearnedProjector, boundary_grad, bottleneck_policy_from,  # noqa: E402
                                 kl_grad_at, kl_loss_for_policy)
from looprank.loops import Policy, Transition, natural_trajectory, run_policy  # noqa: E402
from looprank.metrics import DocAccumulator, ref_stats, shift_labels, summarize, token_metrics  # noqa: E402
from toy import ToyLoop  # noqa: E402

D = 16


def _setup(B=3, n=7, seed=0, lens=None, **kw):
    lm = ToyLoop(d=D, seed=seed, **kw)
    g = torch.Generator().manual_seed(seed + 1)
    ids = torch.randint(0, lm.V, (B, n), generator=g)
    am = torch.ones(B, n, dtype=torch.long)
    if lens is not None:
        for i, L in enumerate(lens):
            am[i, L:] = 0
    ctx = lm.prepare(ids, am)
    return lm, ids, am, ctx, natural_trajectory(lm, ctx)


def _U(r, seed=0, d=D):
    return LA.haar_orthogonal(d, seed, dtype=torch.float64)[:, :r]


def _final(lm, ctx, traj, pol):
    h, _ = run_policy(lm, ctx, traj, pol)
    return lm.readout(h)


# ---------------------------------------------------------------------------------------------- projections
def test_orthogonal_projection_properties():
    U = _U(5)
    P = U @ U.T
    assert torch.allclose(P @ P, P, atol=1e-12) and torch.allclose(P, P.T, atol=1e-12)
    assert LA.orth_error(U) < 1e-12
    W = torch.randn(D, 5, dtype=torch.float64)
    Q = LA.orthonormalize(W)
    assert LA.orth_error(Q) < 1e-12
    # same span as W
    assert torch.allclose(Q @ Q.T @ W, W, atol=1e-10)


def test_rank_zero_equals_zero_update():
    lm, ids, am, ctx, traj = _setup()
    for k in (1, 2, 3):
        a = _final(lm, ctx, traj, Policy("p0", {k: Transition("proj", U=_U(0))}))
        b = _final(lm, ctx, traj, Policy("z", {k: Transition("zero")}))
        assert torch.equal(a, b)


def test_rank_full_identity_numeric_and_bypass():
    lm, ids, am, ctx, traj = _setup()
    full = lm.readout(traj[4])
    I = torch.eye(D, dtype=torch.float64)
    for ks in ((1,), (2,), (3,), (1, 2), (1, 2, 3)):
        byp = _final(lm, ctx, traj, Policy("id", {k: Transition("identity") for k in ks}))
        assert torch.equal(byp, full)
        num = _final(lm, ctx, traj, Policy("I", {k: Transition("proj", U=I) for k in ks}))
        assert (num - full).abs().max() < 1e-10
        Q = _U(D, seed=3)   # any complete orthonormal basis
        num2 = _final(lm, ctx, traj, Policy("Q", {k: Transition("proj", U=Q) for k in ks}))
        assert (num2 - full).abs().max() < 1e-9


def test_frobenius_energy_fraction():
    X = torch.randn(200, D, dtype=torch.float64)
    U = _U(4)
    S = X.T @ X
    assert abs(LA.energy_fraction(U, S) - float((X @ U).square().sum() / X.square().sum())) < 1e-12
    w, V = LA.eig_desc(S)
    assert abs(LA.energy_fraction(V[:, :4], S) - float(w[:4].sum() / w.sum())) < 1e-12


def test_streaming_covariance_and_centered_pca():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(1000, D, generator=g, dtype=torch.float64) @ torch.randn(D, D, generator=g, dtype=torch.float64)
    X = X + 1e4    # large mean offset: naive E[xx']-mu mu' would lose precision
    m = LA.Moments(D)
    for b in range(0, 1000, 137):
        m.update(X[b:b + 137])
    ref_cov = np.cov(X.numpy(), rowvar=False, bias=True)
    assert np.allclose(m.cov().numpy(), ref_cov, rtol=1e-4, atol=1e-3)
    assert np.allclose(m.mean.numpy(), X.mean(0).numpy())
    ref_sm = (X.T @ X / 1000).numpy()
    assert np.allclose(m.second_moment().numpy(), ref_sm, rtol=1e-8)
    # merge of two halves equals one pass
    m1, m2 = LA.Moments(D), LA.Moments(D)
    m1.update(X[:400]); m2.update(X[400:])
    m1.merge(m2)
    assert np.allclose(m1.cov().numpy(), m.cov().numpy(), rtol=1e-6, atol=1e-6)
    # centred PCA top component = sklearn PCA first component (up to sign)
    from sklearn.decomposition import PCA

    pc = PCA(3).fit(X.numpy()).components_
    U = LA.top_basis(m.cov(), 3).double().numpy()
    for i in range(3):
        assert abs(abs(float(pc[i] @ U[:, i])) - 1) < 1e-4
    # state round trip
    m3 = LA.Moments.from_state(m.state())
    assert np.allclose(m3.cov().numpy(), m.cov().numpy())


def test_spectrum_stats():
    st = LA.spectrum_stats([4, 1, 1, 0])
    assert st["stable_rank"] == 1.5 and st["rank_50"] == 1 and st["rank_90"] == 3
    assert abs(st["entropy_eff_rank"] - math.exp(-(2 / 3 * math.log(2 / 3) + 2 * (1 / 6) * math.log(1 / 6)))) < 1e-12


def test_repeated_projection_idempotent():
    lm, ids, am, ctx, traj = _setup()
    U = _U(4)
    x, y = traj[1], traj[2]
    once, _ = Transition("proj", U=U)(x, y, {})
    twice, _ = Transition("proj", U=U)(x, once, {})
    assert (once - twice).abs().max() < 1e-12


# ---------------------------------------------------------------------------------------------- equivalences
def test_shared_fixed_basis_equivalence_stage2_vs_bottleneck():
    """Shared fixed U: consecutive update projection at b1,b2 == cumulative bottleneck with anchor b = h1."""
    lm, ids, am, ctx, traj = _setup()
    for r in (1, 3, 8):
        U = _U(r, seed=r)
        a = _final(lm, ctx, traj, Policy("s2", {1: Transition("proj", U=U), 2: Transition("proj", U=U)}))
        b = _final(lm, ctx, traj, Policy("bn", {1: Transition("bottleneck", U=U), 2: Transition("bottleneck", U=U)}))
        assert (a - b).abs().max() < 1e-10


def test_loop_specific_bases_not_equivalent():
    lm, ids, am, ctx, traj = _setup()
    U1, U2 = _U(3, seed=1), _U(3, seed=2)
    a = _final(lm, ctx, traj, Policy("s2", {1: Transition("proj", U=U1), 2: Transition("proj", U=U2)}))
    b = _final(lm, ctx, traj, Policy("bn", {1: Transition("bottleneck", U=U1), 2: Transition("bottleneck", U=U2)}))
    assert (a - b).abs().max() > 1e-4


def test_static_only_equals_readout2_and_bottleneck_rank0_when_time_invariant():
    lm, ids, am, ctx, traj = _setup()
    so = lm.readout(run_policy(lm, ctx, traj, Policy("so", static_only=True))[0])
    r2 = lm.readout(run_policy(lm, ctx, traj, Policy("r2", readout_at=2))[0])
    bn0 = _final(lm, ctx, traj, Policy("bn0", {1: Transition("bottleneck", U=_U(0)), 2: Transition("bottleneck", U=_U(0))}))
    assert torch.equal(so, r2) and torch.equal(bn0, so)
    # a time-dependent body breaks the equivalence (the check is not vacuous)
    lm2, ids, am, ctx2, traj2 = _setup(time_dependent=True)
    so2 = lm2.readout(run_policy(lm2, ctx2, traj2, Policy("so", static_only=True))[0])
    r22 = lm2.readout(traj2[2])
    assert (so2 - r22).abs().max() > 1e-3


# ---------------------------------------------------------------------------------------------- information flow
def test_true_bottleneck_information_flow():
    """Final output depends on loop outputs only through (b, z = Uᵀ(y−b)): perturb y ⟂ U => identical output."""
    lm, ids, am, ctx, traj = _setup()
    U = _U(4, seed=5)
    pol = Policy("bn", {1: Transition("bottleneck", U=U), 2: Transition("bottleneck", U=U)})
    out1 = _final(lm, ctx, traj, pol)
    # perturb the natural h2 in the orthogonal complement of U: the bottleneck must erase it
    Pperp = torch.eye(D, dtype=torch.float64) - U @ U.T
    noise = torch.randn_like(traj[2]) @ Pperp
    traj_p = list(traj)
    traj_p[2] = traj[2] + noise
    out2 = _final(lm, ctx, traj_p, pol)
    assert (out1 - out2).abs().max() < 1e-10
    # a perturbation inside span(U) does change the output (the bottleneck is not vacuous)
    traj_q = list(traj)
    traj_q[2] = traj[2] + torch.randn_like(traj[2]) @ (U @ U.T)
    assert (_final(lm, ctx, traj_q, pol) - out1).abs().max() > 1e-6
    # the next loop input is reconstructed only from b and z
    y = traj[2]
    new, _ = Transition("bottleneck", U=U)(traj[1], y, {"b": traj[1]})
    z = (y - traj[1]) @ U
    assert (new - (traj[1] + z @ U.T)).abs().max() < 1e-12


def test_shuffled_z_uses_other_rows():
    lm, ids, am, ctx, traj = _setup(B=3)
    U = _U(4)
    perm = torch.tensor([1, 2, 0])
    new, _ = Transition("bn_shuffle", U=U, perm=perm)(traj[1], traj[2], {"b": traj[1]})
    z = (traj[2] - traj[1]) @ U
    assert (new - (traj[1] + z[perm] @ U.T)).abs().max() < 1e-12


def test_closed_loop_vs_open_loop():
    lm, ids, am, ctx, traj = _setup()
    U = _U(3, seed=7)
    closed = _final(lm, ctx, traj, Policy("c", {1: Transition("proj", U=U), 2: Transition("proj", U=U)}))
    openl = _final(lm, ctx, traj, Policy("o", {1: Transition("openloop_proj", U=U), 2: Transition("openloop_proj", U=U),
                                               3: Transition("openloop_proj", U=torch.eye(D, dtype=torch.float64))}))
    # open loop = h1 + P δ1_nat + P δ2_nat + δ3_nat (no re-execution)
    P = U @ U.T
    d = [traj[i + 1] - traj[i] for i in range(4)]
    manual = lm.readout(traj[1] + d[1] @ P + d[2] @ P + d[3])
    assert (openl - manual).abs().max() < 1e-10
    assert (closed - openl).abs().max() > 1e-4          # closed loop really re-executes the nonlinear body
    # closed loop re-executes exactly loops 3 and 4 after a b1 intervention
    lm.calls = []
    run_policy(lm, ctx, traj, Policy("c", {1: Transition("proj", U=U)}))
    assert lm.calls == [3, 4]


def test_intervention_does_not_change_earlier_loops_and_is_causal():
    lm, ids, am, ctx, traj = _setup(B=2, n=9)
    U = _U(2)
    snapshot = [t.clone() for t in traj]
    lm.calls = []
    pol = Policy("c", {2: Transition("proj", U=U)})
    h, info = run_policy(lm, ctx, traj, pol, track=True)
    assert 2 not in info["state_err"] and sorted(info["state_err"]) == [3, 4]   # boundary 2 writes h3 first
    assert lm.calls == [4]                                    # loops 1..3 are never re-run (shared, unmodified)
    assert all(torch.equal(a, b) for a, b in zip(snapshot, traj))          # trajectory tensors not mutated
    # causality: change the token at position p; all outputs at positions < p are unchanged under any policy
    p = 5
    ids2 = ids.clone()
    ids2[:, p] = (ids2[:, p] + 1) % lm.V
    ctx2 = lm.prepare(ids2, am)
    traj2 = natural_trajectory(lm, ctx2)
    for pol in (Policy("full"), Policy("bn", {1: Transition("bottleneck", U=U), 2: Transition("bottleneck", U=U)}),
                Policy("so", static_only=True)):
        a = _final(lm, ctx, traj, pol)
        b = _final(lm, ctx2, traj2, pol)
        assert (a[:, :p] - b[:, :p]).abs().max() < 1e-12
        assert (a[:, p:] - b[:, p:]).abs().max() > 1e-6


def test_batch_independence_with_padding():
    lm, ids, am, ctx, traj = _setup(B=3, n=8, lens=[8, 5, 3])
    U = _U(4)
    pol = Policy("bn", {1: Transition("bottleneck", U=U), 2: Transition("bottleneck", U=U)})
    full = _final(lm, ctx, traj, pol)
    for i, L in enumerate([8, 5, 3]):
        c1 = lm.prepare(ids[i:i + 1, :L], am[i:i + 1, :L])
        t1 = natural_trajectory(lm, c1)
        one = _final(lm, c1, t1, pol)
        assert (one[0] - full[i, :L]).abs().max() < 1e-10


# ---------------------------------------------------------------------------------------------- metrics
def test_shifted_nll_masking_and_kl():
    torch.manual_seed(0)
    B, n, V = 2, 6, 9
    ids = torch.randint(0, V, (B, n))
    am = torch.tensor([[1] * 6, [1] * 4 + [0] * 2])
    labels, valid = shift_labels(ids, am)
    assert valid.sum() == 5 + 3
    assert torch.equal(labels[0, :5], ids[0, 1:])
    logits = torch.randn(B, n, V, dtype=torch.float64)
    tm = token_metrics(logits, labels, valid, ref_stats(logits))
    lp = torch.log_softmax(logits, -1)
    man = sum(-lp[b, i, ids[b, i + 1]] for b in range(B) for i in range(n - 1) if am[b, i + 1] and am[b, i])
    assert abs(float(tm["nll"].sum()) - float(man)) < 1e-9
    assert float(tm["kl"].abs().max()) < 1e-6                     # KL(p‖p) = 0
    assert float(tm["top1"].sum()) == float(valid.sum())
    other = logits + torch.randn_like(logits)
    tm2 = token_metrics(other, labels, valid, ref_stats(logits))
    p, q = torch.softmax(logits, -1), torch.log_softmax(other, -1)
    kl_man = ((p * (torch.log(p) - q)).sum(-1) * valid).sum()
    assert abs(float(tm2["kl"].sum()) - float(kl_man)) < 1e-6 and float(tm2["kl"].min()) >= 0
    acc = DocAccumulator()
    acc.add("c", ["d0", "d1"], tm2, valid)
    s = summarize(acc.to_frame())
    assert abs(s.loc["c", "nll"] - float(tm2["nll"].sum() / valid.sum())) < 1e-9


def test_bootstrap_aggregation():
    rng = np.random.default_rng(0)
    nd = 40
    ntok = rng.integers(50, 500, nd).astype(float)
    full = ntok * 2.0 + rng.normal(0, 5, nd)
    static = full + ntok * 0.5
    comp = full + ntok * 0.1
    W = ST.boot_weights(nd, B=500, seed=1)
    assert np.allclose(W.sum(1), nd)
    r = ST.lm_compare(ntok, full, static, comp, W=W)
    assert abs(r["dnll"] - 0.1) < 1e-9 and abs(r["D"] - 0.5) < 1e-9 and abs(r["R"] - 0.8) < 1e-9
    assert r["D_valid"] and r["dnll_lo"] - 1e-12 <= r["dnll"] <= r["dnll_hi"] + 1e-12
    # token weighting: mean of ratios != ratio of sums; we must use ratio of sums
    assert abs(r["nll_full"] - full.sum() / ntok.sum()) < 1e-12
    # retention is not clipped
    r2 = ST.lm_compare(ntok, full, static, static + ntok * 0.2, W=W)
    assert r2["R"] < 0
    # invalid denominator -> INCONCLUSIVE
    r3 = ST.lm_compare(ntok, full, full + rng.normal(0, 1, nd), comp, W=W)
    assert r3["R_status"] == "INCONCLUSIVE"
    a = ST.acc_paired(np.ones(100), np.r_[np.ones(90), np.zeros(10)], W=ST.boot_weights(100, B=200))
    assert abs(a["diff_pp"] - 10) < 1e-9


# ---------------------------------------------------------------------------------------------- functional
def test_zero_gradient_fisher_pitfall():
    """∇ KL(p_full‖p) at the clean point is ~0, while the sampled-score Fisher is not."""
    lm, ids, am, ctx, traj = _setup()
    labels, valid = shift_labels(ids, am)
    lpf = torch.log_softmax(lm.readout(traj[4]), -1)
    g_kl = kl_grad_at(lm, ctx, traj, 1, lpf, valid)
    assert float(g_kl.abs().max()) < 1e-10
    gen = torch.Generator().manual_seed(0)
    sampled = torch.multinomial(lpf.exp().reshape(-1, lm.V), 1, generator=gen).reshape(labels.shape)
    g_f, _ = boundary_grad(lm, ctx, traj, 1, 1.0, labels, valid, mode="fisher", sampled=sampled)
    assert float(g_f.abs().max()) > 1e-3
    # the Fisher of logits is E[(e_y − p)(e_y − p)ᵀ] = diag(p) − ppᵀ: check by Monte Carlo on a single row
    p = torch.softmax(torch.randn(5, dtype=torch.float64), 0)
    ys = torch.multinomial(p, 200000, replacement=True)
    E = torch.nn.functional.one_hot(ys, 5).double() - p
    assert torch.allclose(E.T @ E / len(ys), torch.diag(p) - torch.outer(p, p), atol=5e-3)


def test_boundary_grad_matches_finite_difference():
    lm, ids, am, ctx, traj = _setup()
    labels, valid = shift_labels(ids, am)
    for k, tau in ((1, 1.0), (1, 0.5), (2, 0.0), (3, 1.0)):
        g, L0 = boundary_grad(lm, ctx, traj, k, tau, labels, valid)
        v = torch.randn_like(g)
        eps = 1e-6
        x, y = traj[k], traj[k + 1]
        s = x + tau * (y - x) + eps * v
        h = s
        for t in range(k + 2, lm.T + 1):
            h = lm.body(h, ctx, t)
        lp = torch.log_softmax(lm.readout(h), -1)
        L1 = float((-lp.gather(-1, labels.unsqueeze(-1)).squeeze(-1) * valid).sum())
        assert abs((L1 - L0) / eps - float((g.double() * v).sum())) < 1e-4 * max(1, abs((L1 - L0) / eps))


def test_learned_projector_only_U_changes_and_frozen_backbone():
    lm, ids, am, ctx, traj = _setup()
    labels, valid = shift_labels(ids, am)
    before = [p.clone() for p in lm.params()]
    lpf = torch.log_softmax(lm.readout(traj[4]), -1)
    proj = LearnedProjector(_U(3, seed=11))
    opt = torch.optim.Adam(proj.parameters(), lr=1e-2)
    losses = []
    for _ in range(30):
        U = proj.U().double()
        loss = kl_loss_for_policy(lm, ctx, traj, bottleneck_policy_from(U, (1, 2)), lpf, valid)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
        assert LA.orth_error(proj.U()) < 1e-5
    assert losses[-1] < losses[0]
    for a, b in zip(before, lm.params()):
        assert torch.equal(a, b)


# ---------------------------------------------------------------------------------------------- config freeze
def test_config_hash_verification(tmp_path, monkeypatch):
    from looprank import freeze

    monkeypatch.setattr(freeze, "git_commit", lambda: {"commit": "abc", "dirty_files": []})
    monkeypatch.setattr(freeze, "code_dirty", lambda: [])
    cfg = {"ranks": [32, 64], "seed": 1}
    p = tmp_path / "c.json"
    freeze.write_frozen(cfg, p)
    out = freeze.verify_frozen(p)
    assert out["config"]["ranks"] == [32, 64]
    d = json.loads(p.read_text())
    d["ranks"] = [32, 128]
    p.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
    with pytest.raises(RuntimeError):
        freeze.verify_frozen(p)
    monkeypatch.setattr(freeze, "code_dirty", lambda: [" M src/x.py"])
    freeze.write_frozen(cfg, p)
    with pytest.raises(RuntimeError):
        freeze.verify_frozen(p)


def test_seed_for_deterministic_and_distinct():
    from looprank.common import seed_for

    assert seed_for("a", 1) == seed_for("a", 1) and seed_for("a", 1) != seed_for("a", 2)
