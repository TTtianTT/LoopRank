"""Analytic parameter and FLOP accounting (PILOT_V3_PLAN.md §4.3–4.4).

Forward FLOPs per token: 2 m n per matmul; causal attention core 2 · 2 · d · n_ctx_avg per layer with the average
causal context (n + 1) / 2 for sequence length n. Training = 3 × forward (backward = 2 × forward), plus the
per-step QR / retraction cost of the interface amortised over the tokens of one step. Element-wise work (norms,
RoPE, softmax, SwiGLU, embedding gather) is not counted in FLOPs; it is included in every measured time.
"""
from __future__ import annotations

from .model import ArchConfig, LMConfig


def param_counts(cfg: LMConfig, arch: ArchConfig):
    d, f, V = cfg.d, cfg.ffn, cfg.vocab
    per_layer = 4 * d * d + 3 * d * f + 2 * d
    shared = cfg.n_layers * per_layer + d
    emb = V * d
    r = arch.r if arch.kind not in ("A", "S") and not arch.identity_U else 0     # S: zero extra parameters
    iface = d * r
    gate = 0
    if arch.kind == "C":
        gate = {"token": 2 * r * r + r, "const": r, "scale": r * r + r}[arch.gate]
    trainable_iface = 0 if arch.fixed_U else iface
    return {"embedding": emb, "per_layer": per_layer, "shared_stack": shared, "non_embedding": shared + iface + gate,
            "interface_U": iface, "gate": gate, "total": emb + shared + iface + gate,
            "trainable": emb + shared + trainable_iface + gate, "effective_depth_layers": cfg.n_layers * arch.loops}


def flops_per_token(cfg: LMConfig, arch: ArchConfig, seq=512, tokens_per_step=65536):
    d, f, V, L = cfg.d, cfg.ffn, cfg.vocab, cfg.n_layers
    mm_layer = 2 * (4 * d * d + 3 * d * f)
    attn_layer = 2 * 2 * d * (seq + 1) / 2
    loop = L * (mm_layer + attn_layer)
    head = 2 * V * d
    T = arch.loops
    fwd_backbone = T * loop + head
    r = 0 if arch.kind in ("A", "S") or arch.identity_U else arch.r   # S: slicing/concat only (memory ops, no FLOPs)
    n_bound = max(T - 2, 0) if arch.kind != "A" else 0
    iface = n_bound * (2 * d * r + 2 * d * r)            # encode U^T v and decode U z per boundary (B, Bu, D1, D2, D2c)
    gate = 0
    if arch.kind == "C":
        gate = n_bound * {"token": 2 * r * 2 * r + 6 * r, "const": 4 * r, "scale": 2 * r * r + 6 * r}[arch.gate]
    fwd = fwd_backbone + iface + gate
    qr_step = 0
    if r > 0 and not arch.fixed_U:
        qr_step = 2 * (4 * d * r * r)                     # forward QR (≈ 2 d r^2 · 2) + retraction QR
    train = 3 * fwd + qr_step / tokens_per_step
    return {"fwd": fwd, "fwd_backbone": fwd_backbone, "fwd_interface": iface, "fwd_gate": gate,
            "train": train, "qr_per_step": qr_step}
