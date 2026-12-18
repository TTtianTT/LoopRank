"""Stage 0: model correctness audit (A–K), dtype effects, loop baselines on dev sets, throughput.

GPU job:  scripts/slurm/submit.sh --name stage0 --time 00:40:00 -- scripts/stage0_audit.py
Writes results/pilot_v1/stage0/{audit.json, baselines_*.parquet} and MODEL_AUDIT.md (via write_model_audit).
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank import linalg as LA  # noqa: E402
from looprank.common import DATA, RES, ROOT, env_record, job_info, write_json  # noqa: E402
from looprank.data import SeqSet, batches  # noqa: E402
from looprank.engine import evaluate, natural_norm_stats  # noqa: E402
from looprank.loops import OuroLoop, Policy, Transition, natural_trajectory, run_policy  # noqa: E402
from looprank.metrics import shift_labels  # noqa: E402
from looprank.model_io import MODEL_REVISIONS, load_model, param_fingerprint  # noqa: E402

OUT = RES / "stage0"


def mx(a, b):
    return float((a.float() - b.float()).abs().max())


def cmp(a, b, valid=None):
    a, b = a.float(), b.float()
    d = (a - b)
    if valid is not None:
        d = d[valid]
        a, b = a[valid], b[valid]
    return {"max_abs": float(d.abs().max()) if d.numel() else 0.0,
            "rel_l2": float(d.norm() / (b.norm() + 1e-12)),
            "top1_agree": float((a.argmax(-1) == b.argmax(-1)).float().mean())}


def nll_of(logits, labels, valid):
    lp = torch.log_softmax(logits.float(), -1)
    t = -lp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return float((t * valid).sum() / valid.sum())


def main():
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rep = {"env": env_record(), "model_id": "ByteDance/Ouro-1.4B", "revision": MODEL_REVISIONS["ByteDance/Ouro-1.4B"]}
    model = load_model("ByteDance/Ouro-1.4B")
    lm = OuroLoop(model)
    cfg = model.config
    rep["model"] = {"dtype": str(lm.dtype), "attn_implementation": cfg._attn_implementation, "T": lm.T, "L": lm.L,
                    "d": lm.d, "vocab": cfg.vocab_size, "n_params": sum(p.numel() for p in model.parameters()),
                    "use_cache_config_default": cfg.use_cache, "early_exit_threshold": getattr(cfg, "early_exit_threshold", None),
                    "rms_norm_eps": cfg.rms_norm_eps, "tie_word_embeddings": cfg.tie_word_embeddings,
                    "layer_types": sorted(set(cfg.layer_types)), "core_children": [n for n, _ in model.model.named_children()],
                    "layer_children": [n for n, _ in model.model.layers[0].named_children()]}
    rep["model_source_file"] = str(type(model).__module__)
    fp0 = param_fingerprint(model)
    rep["param_fingerprint_start"] = fp0

    dev = SeqSet.load(DATA / "wt_dev.npz")
    sub_idx, ids, am = next(batches(dev, 8))
    ids_d, am_d = ids.to(lm.device), am.to(lm.device)
    labels, valid = shift_labels(ids_d, am_d)
    vb = valid.bool()
    A = {}

    # ---------------- A/D: official forward vs explicit loop
    with torch.no_grad():
        off = model(input_ids=ids_d, attention_mask=am_d, use_cache=False, exit_at_step=lm.T - 1,
                    use_weighted_exit=False).logits
        out_core, hs_list, gates = model.model(input_ids=ids_d, attention_mask=am_d, use_cache=False)
        ctx = lm.prepare(ids, am)
        traj = natural_trajectory(lm, ctx)
        mine = lm.readout(traj[lm.T])
    A["A_official_vs_explicit_logits"] = cmp(mine, off, vb)
    A["A_hidden_states_list_vs_explicit"] = {f"h{t}": mx(hs_list[t - 1], traj[t]) for t in range(1, lm.T + 1)}
    A["D_lm_head_h4_vs_official"] = cmp(model.lm_head(hs_list[-1]), off, vb)
    with torch.no_grad():
        dflt = model(input_ids=ids_d, attention_mask=am_d, use_cache=False).logits
        # labels path: the official loss uses the expected (weighted early-exit) logits
        lab = ids_d.clone()
        lab[am_d == 0] = -100
        out_l = model(input_ids=ids_d, attention_mask=am_d, labels=lab, use_cache=False, exit_at_step=lm.T - 1)
    A["default_call_vs_exit_at_step3"] = cmp(dflt, off, vb)
    A["labels_path"] = {"official_loss_with_labels": float(out_l.loss), "our_nll_lm_head_h4": nll_of(off, labels, valid),
                        "logits_with_labels_vs_exit3": cmp(out_l.logits, off, vb),
                        "note": "with labels, OuroForCausalLM.forward uses the expected (gate-weighted) logits; "
                                "we never pass labels and compute NLL from lm_head(h_4)"}

    # ---------------- B/C: hooks (no-op), call counts, order, pre/post norm
    counts, trace, pre, post = {}, [], {}, {}

    def mk(key):
        def hook(mod, args, out):
            counts[key] = counts.get(key, 0) + 1
            trace.append((counts[key], key))
            h = out[0] if isinstance(out, tuple) else out
            if key == lm.L:
                pre[counts[key]] = h.detach().clone()
            if key == "norm":
                post[counts[key]] = h.detach().clone()
            return out
        return hook

    hs = [layer.register_forward_hook(mk(i + 1)) for i, layer in enumerate(model.model.layers)]
    hs.append(model.model.norm.register_forward_hook(mk("norm")))
    try:
        with torch.no_grad():
            hooked = model(input_ids=ids_d, attention_mask=am_d, use_cache=False, exit_at_step=lm.T - 1,
                           use_weighted_exit=False).logits
    finally:
        for h in hs:
            h.remove()
    A["B_noop_hooks_vs_none"] = cmp(hooked, off, vb)
    exp_order = [(t, l) for t in range(1, lm.T + 1) for l in list(range(1, lm.L + 1)) + ["norm"]]
    A["C_call_counts"] = {str(k): v for k, v in counts.items()}
    A["C_all_called_T_times"] = all(v == lm.T for v in counts.values()) and len(counts) == lm.L + 1
    A["C_order_ok"] = trace == exp_order
    with torch.no_grad():
        A["C_post_equals_norm_of_pre"] = {t: mx(model.model.norm(pre[t]), post[t]) for t in pre}
        A["C_post_equals_explicit_h_t"] = {t: mx(post[t], traj[t]) for t in post}
        real = am_d.bool()
        A["C_pre_vs_post_norm_mean_token_norm"] = {t: [float(pre[t].float().norm(dim=-1)[real].mean()),
                                                       float(post[t].float().norm(dim=-1)[real].mean())] for t in pre}
    A["registered_hooks_after"] = sum(len(m._forward_hooks) for m in list(model.model.layers) + [model.model.norm])
    del hooked, pre, post

    # ---------------- time invariance of F (current_ut unused without cache)
    with torch.no_grad():
        f_a = lm.body(traj[1], ctx, 2)
        f_b = lm.body(traj[1], ctx, 4)
        f_c = lm.body(traj[1], ctx, 1)
    A["F_time_invariance"] = {"F(h1)@ut1 vs @ut3": mx(f_a, f_b), "@ut0 vs @ut1": mx(f_c, f_a), "F(h1) vs h2": mx(f_a, traj[2])}

    # ---------------- E/F: identities and zeros, static-only
    d = lm.d
    I = torch.eye(d, device=lm.device)
    Q = LA.haar_orthogonal(d, 123, device=lm.device)
    full = mine
    res_E, res_F = {}, {}
    with torch.no_grad():
        for ks in ((1,), (2,), (3,), (1, 2), (1, 2, 3)):
            name = "b" + "".join(map(str, ks))
            h, _ = run_policy(lm, ctx, traj, Policy("id", {k: Transition("identity") for k in ks}))
            res_E[f"bypass_{name}"] = cmp(lm.readout(h), full, vb)
            h, _ = run_policy(lm, ctx, traj, Policy("I", {k: Transition("proj", U=I) for k in ks}))
            res_E[f"numeric_U=I_{name}"] = cmp(lm.readout(h), full, vb)
            h, _ = run_policy(lm, ctx, traj, Policy("Q", {k: Transition("proj", U=Q) for k in ks}))
            res_E[f"numeric_full_random_basis_{name}"] = cmp(lm.readout(h), full, vb)
            h0_, _ = run_policy(lm, ctx, traj, Policy("p0", {k: Transition("proj", U=Q[:, :0]) for k in ks}))
            hz, _ = run_policy(lm, ctx, traj, Policy("z", {k: Transition("zero") for k in ks}))
            res_F[f"rank0_vs_zero_{name}"] = cmp(lm.readout(h0_), lm.readout(hz), vb)
        h, _ = run_policy(lm, ctx, traj, Policy("bnQ", {k: Transition("bottleneck", U=Q) for k in (1, 2)}))
        res_E["bottleneck_rank_d_vs_full"] = cmp(lm.readout(h), full, vb)
        so, _ = run_policy(lm, ctx, traj, Policy("so", static_only=True))
        bn0, _ = run_policy(lm, ctx, traj, Policy("bn0", {k: Transition("bottleneck", U=Q[:, :0]) for k in (1, 2)}))
        z12, _ = run_policy(lm, ctx, traj, Policy("z12", {k: Transition("zero") for k in (1, 2)}))
        r2 = lm.readout(traj[2])
        res_F["static_only_vs_readout2"] = cmp(lm.readout(so), r2, vb)
        res_F["bottleneck_rank0_vs_static_only"] = cmp(lm.readout(bn0), lm.readout(so), vb)
        res_F["zero_b1b2_vs_static_only"] = cmp(lm.readout(z12), lm.readout(so), vb)
        z123, _ = run_policy(lm, ctx, traj, Policy("z123", {k: Transition("zero") for k in (1, 2, 3)}))
        res_F["zero_b123_vs_readout1"] = cmp(lm.readout(z123), lm.readout(traj[1]), vb)
        # shared-U equivalence in bf16
        U = Q[:, :128]
        s2, _ = run_policy(lm, ctx, traj, Policy("s2", {k: Transition("proj", U=U) for k in (1, 2)}))
        bn, _ = run_policy(lm, ctx, traj, Policy("bn", {k: Transition("bottleneck", U=U) for k in (1, 2)}))
        res_E["shared_U_stage2_b12_vs_bottleneck_bf16"] = {**cmp(lm.readout(s2), lm.readout(bn), vb),
                                                           "nll_s2": nll_of(lm.readout(s2), labels, valid),
                                                           "nll_bn": nll_of(lm.readout(bn), labels, valid)}
    A["E_identity"] = res_E
    A["F_zero_and_static"] = res_F

    # ---------------- G: intervention via official forward + hooks == explicit runner; earlier loops untouched
    U = Q[:, :64]
    st = {}

    def g_hook(mod, args, out):
        c = st["c"] = st.get("c", 0) + 1
        st[f"in{c}"] = out.detach().clone()
        if c == 3:   # it3 post-norm = h_3: replace by x + P(y − x) with x = h_2 (it2 post)
            x = st["in2"].float()
            y = out.float()
            new = (x + ((y - x) @ U) @ U.T).to(out.dtype)
            st["in3_new"] = new
            return new
        return out

    hk = model.model.norm.register_forward_hook(g_hook)
    try:
        with torch.no_grad():
            off_iv = model(input_ids=ids_d, attention_mask=am_d, use_cache=False, exit_at_step=lm.T - 1,
                           use_weighted_exit=False).logits
    finally:
        hk.remove()
    with torch.no_grad():
        h, _ = run_policy(lm, ctx, traj, Policy("b2", {2: Transition("proj", U=U)}))
    A["G_official_hook_intervention_vs_runner"] = cmp(lm.readout(h), off_iv, vb)
    A["G_earlier_loops_unchanged"] = {"h1": mx(st["in1"], traj[1]), "h2": mx(st["in2"], traj[2])}
    A["G_intervention_effect_size"] = cmp(off_iv, off, vb)

    # ---------------- H: causality (modify token p in row 0)
    p = 200
    ids2 = ids.clone()
    ids2[0, p] = (ids2[0, p] + 17) % cfg.vocab_size
    ctx2 = lm.prepare(ids2, am)
    with torch.no_grad():
        traj2 = natural_trajectory(lm, ctx2)
        Hres = {}
        for pol in (Policy("full"), Policy("bn64", {k: Transition("bottleneck", U=U) for k in (1, 2)}),
                    Policy("so", static_only=True)):
            a, _ = run_policy(lm, ctx, traj, pol)
            b, _ = run_policy(lm, ctx2, traj2, pol)
            la, lb = lm.readout(a), lm.readout(b)
            Hres[pol.name] = {"max_diff_before_p": mx(la[0, :p], lb[0, :p]), "max_diff_from_p": mx(la[0, p:], lb[0, p:]),
                              "other_rows_max_diff": mx(la[1:], lb[1:])}
    A["H_causality_p200"] = Hres

    # ---------------- I: batch independence (row alone vs in padded batch), bf16 and the bottleneck policy
    Ires = {}
    with torch.no_grad():
        for i in (0, 7):
            L = int(am[i].sum())
            c1 = lm.prepare(ids[i:i + 1, :L], am[i:i + 1, :L])
            t1 = natural_trajectory(lm, c1)
            for pol in (Policy("full"), Policy("bn64", {k: Transition("bottleneck", U=U) for k in (1, 2)})):
                a, _ = run_policy(lm, c1, t1, pol)
                b, _ = run_policy(lm, ctx, traj, pol)
                Ires[f"row{i}_{pol.name}"] = cmp(lm.readout(a)[0, :L - 1], lm.readout(b)[i, :L - 1])
    A["I_batch_independence_bf16"] = Ires

    # ---------------- dtype: fp32 copy
    dt = {}
    model32 = load_model("ByteDance/Ouro-1.4B", dtype=torch.float32)
    lm32 = OuroLoop(model32)
    with torch.no_grad():
        c32 = lm32.prepare(ids, am)
        t32 = natural_trajectory(lm32, c32)
        l32 = lm32.readout(t32[lm.T])
        dt["bf16_vs_fp32_logits"] = cmp(mine, l32, vb)
        dt["nll_bf16"] = nll_of(mine, labels, valid)
        dt["nll_fp32"] = nll_of(l32, labels, valid)
        for name, pol in (("static", Policy("so", static_only=True)),
                          ("bn_rand64", Policy("bn", {k: Transition("bottleneck", U=U) for k in (1, 2)})),
                          ("proj_rand64_b2", Policy("p", {2: Transition("proj", U=U)}))):
            a, _ = run_policy(lm, ctx, traj, pol)
            b, _ = run_policy(lm32, c32, t32, pol)
            dt[f"{name}_nll_bf16"] = nll_of(lm.readout(a), labels, valid)
            dt[f"{name}_nll_fp32"] = nll_of(lm32.readout(b), labels, valid)
        # batch independence in fp32
        i = 7
        L = int(am[i].sum())
        c1 = lm32.prepare(ids[i:i + 1, :L], am[i:i + 1, :L])
        t1 = natural_trajectory(lm32, c1)
        dt["I_batch_independence_fp32_row7"] = cmp(lm32.readout(t1[lm.T])[0, :L - 1], l32[i, :L - 1])
    A["dtype"] = dt
    del model32, lm32, t32, c32
    torch.cuda.empty_cache()

    # ---------------- gradient smoke (memory / time) for Stage 3
    from looprank.functional import boundary_grad

    torch.cuda.synchronize()
    tg = time.time()
    g, _ = boundary_grad(lm, ctx, traj, 1, 0.5, labels, valid)
    torch.cuda.synchronize()
    A["grad_smoke"] = {"seconds_b1_tau0.5_bs8": time.time() - tg, "grad_norm_mean": float(g.norm(dim=-1)[am_d.bool()].mean()),
                       "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30}

    # ---------------- throughput
    thr = {}
    for bs in (16, 32):
        it = batches(dev, bs)
        _, ids_t, am_t = next(it)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            c = lm.prepare(ids_t, am_t)
            tr = natural_trajectory(lm, c)
            lg = lm.readout(tr[lm.T])
            torch.cuda.synchronize()
            t1 = time.time()
            for _ in range(3):
                _ = lm.body(tr[1], c, 2)
            torch.cuda.synchronize()
            t2 = time.time()
        ntok = float(am_t.sum())
        thr[f"bs{bs}"] = {"tokens": ntok, "full_forward_s": t1 - t0, "per_body_s": (t2 - t1) / 3,
                          "tokens_per_s_full": ntok / (t1 - t0)}
        del tr, lg, c
    A["throughput"] = thr
    rep["audit"] = A

    # ---------------- K: frozen backbone
    rep["param_fingerprint_end_of_audit"] = param_fingerprint(model)
    rep["K_frozen_backbone_ok"] = rep["param_fingerprint_end_of_audit"] == fp0
    write_json(OUT / "audit.json", rep)

    # ---------------- baselines on dev sets (early readouts + static only)
    base = {}
    for name in ("wt_dev", "c4_dev"):
        ss = SeqSet.load(DATA / f"{name}.npz")

        def pols(idx, B):
            return [Policy("full"), Policy("readout1", readout_at=1), Policy("readout2", readout_at=2),
                    Policy("readout3", readout_at=3), Policy("static_only", static_only=True),
                    Policy("zero_b1b2", {1: Transition("zero"), 2: Transition("zero")}),
                    Policy("zero_b123", {k: Transition("zero") for k in (1, 2, 3)})]

        df, dg = evaluate(lm, ss, pols, batch_size=32, track=True)
        df.to_parquet(OUT / f"baselines_{name}.parquet")
        dg.to_parquet(OUT / f"baselines_diag_{name}.parquet")
        g = df.groupby("cfg").sum(numeric_only=True)
        base[name] = {c: {"nll": float(g.loc[c, "nll"] / g.loc[c, "n_tok"]), "ppl": float(np.exp(g.loc[c, "nll"] / g.loc[c, "n_tok"])),
                          "kl": float(g.loc[c, "kl"] / g.loc[c, "n_tok"]), "top1": float(g.loc[c, "top1"] / g.loc[c, "n_tok"]),
                          "acc": float(g.loc[c, "correct"] / g.loc[c, "n_tok"])} for c in g.index}
        base[name]["_n_tok"] = float(g.loc["full", "n_tok"])
        base[name]["_n_docs"] = int(df[df.cfg == "full"].doc.nunique())
        base[name]["_norms"] = natural_norm_stats(lm, ss)
    rep["baselines_dev"] = base
    rep["param_fingerprint_end"] = param_fingerprint(model)
    rep["K_frozen_backbone_ok"] = rep["param_fingerprint_end"] == fp0
    rep["elapsed_s"] = time.time() - t_start
    write_json(OUT / "audit.json", rep)
    job_info({"script": "stage0_audit", "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30})
    subprocess.run([sys.executable, str(ROOT / "scripts/write_model_audit.py")], check=False)
    print(json.dumps({k: rep[k] for k in ("K_frozen_backbone_ok", "elapsed_s")}, indent=1))


if __name__ == "__main__":
    main()
