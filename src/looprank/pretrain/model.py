"""Pilot v3: controlled looped decoder-only LMs trained from scratch (PILOT_V3_PLAN.md §4).

Shared computation (identical for every architecture):

    e        = Emb(ids)                                   tied input/output embedding, no scaling
    F_θ(x)   = Norm_∂( L_6 ∘ … ∘ L_1 (x) )                6 pre-norm residual blocks + one shared loop-boundary RMSNorm
    L_i(x)   = x + Attn(RMSNorm(x));  x + SwiGLU(RMSNorm(x))      (causal SDPA, RoPE, no bias, no dropout)
    logits   = F-output @ Embᵀ                            (the LM head reads the post-norm output of the last loop)

Every loop applies exactly the same F_θ (same parameters, same norm placement). Architectures differ only in what
is passed from one loop to the next:

    A  (standard)      h_0 = e,  h_t = F(h_{t-1}),  t = 1..T,                    logits from h_T
    B  (LoopRank)      b = F(e);  z_1 = 0;  for t = 1..T-2:  y = F(b + U z_t),  u = Uᵀ(y − b),  z_{t+1} = u
                       logits from F(b + U z_{T-1})                               (T applications of F, like A)
    C  (gated)         as B, with z_{t+1} = (1 − g) ⊙ z_t + g ⊙ u
                       gate 'token':  g = σ(W_g [z_t; u] + c)      gate 'const': g = σ(c)
                       gate 'scale':  z_{t+1} = 2σ(A u + c) ⊙ u   (v2 multiplicative gate; no carry-over of z_t)
    D1 (absolute)      as B, with u = Uᵀ y  (no anchor subtraction in the encoder; decoder still adds b)
    D2 (no anchor)     as B, with x = U Uᵀ y  (loops ≥ 3 see only the r-dim state; loop 2 sees b as in B)
    D3 (fixed random)  B with U frozen at a Haar-random orthonormal frame

U ∈ R^{d×r} is column-orthonormal: U = QR(Ũ) (sign-fixed, float32, differentiable), and Ũ ← U after every
optimizer step (retraction, see ``retract_``). Interface / gate arithmetic is float32 (outside autocast); the
residual stream is float32 and all matmuls inside F run in bf16 under autocast.

r = 0 makes B exactly the 2-loop model (x ≡ b); r = d with ``identity_U`` makes B exactly the T-loop model (x ≡ y).

Pilot v4 additions (PILOT_V4_PLAN.md §3; the v3 code path above is unchanged and is still used for every v3 kind when
no boundary hook is given):

    D2  (legacy)       the v3 implementation of "D2": x = U Uᵀ (y − b)  (NOT the planned x = U Uᵀ y; PILOT_V3_ERRATA.md)
    D2c (corrected)    x = U Uᵀ y at both restricted boundaries (no anchor; loop 2 still reads b)
    Bu  (update form)  x ← x + U Uᵀ (F(x) − x)   — equal to B in exact arithmetic when UᵀU = I (no stored anchor)
    S   (channel split) x ← concat(x[..., :d−r], F(x)[..., d−r:])   (split='last'; 'first' / 'interleave' / 'perm'
                       use other fixed coordinate sets).  Zero extra parameters; F always runs on all d channels.
                       S_r ≡ B_r with U fixed to the coordinate frame of the dynamic channels.

All kinds share the same boundary indexing: boundary t = 1 produces the state read by loop 3, t = 2 the state read by
loop 4 (T = 4); the first loop (b = F(e)) and the last loop (read by the LM head) are always full.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn.functional as Fn
from torch import nn

# cuDNN SDPA raises "No valid execution plans built" on B300 with torch 2.11 (GPU audit, job 87600); every v3 run
# uses the Flash (or memory-efficient) SDPA backend instead. Identical for all architectures.
torch.backends.cuda.enable_cudnn_sdp(False)


@dataclass
class LMConfig:
    vocab: int = 32000
    d: int = 512
    n_layers: int = 6
    n_heads: int = 8
    ffn: int = 1408
    max_len: int = 512
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    init_std: float = 0.02

    @property
    def head_dim(self):
        return self.d // self.n_heads


@dataclass
class ArchConfig:
    kind: str = "A"            # A | B | C | D1 | D2 (legacy) | D2c | Bu | S   (D3 = kind 'B' with fixed_U=True)
    loops: int = 4
    r: int = 0
    gate: str | None = None    # C only: token | const | scale
    fixed_U: bool = False      # D3
    identity_U: bool = False   # boundary test only: r = d and x ≡ y exactly
    gate_init_c: float = 0.0   # initial gate bias (token/const): σ(0) = 0.5
    split: str = "last"        # S only: which r coordinates are dynamic: last | first | interleave | perm
    split_seed: int = 0        # S with split='perm': seed of the fixed random coordinate subset

    def name(self):
        if self.kind == "A":
            return f"A{self.loops}"
        if self.kind == "S":
            sfx = "" if self.split == "last" else f"-{self.split}"
            return f"S{self.r}{sfx}" + ("" if self.loops == 4 else f"-T{self.loops}")
        base = {"B": "B", "C": "C", "D1": "D1-", "D2": "D2-", "D2c": "D2c-", "Bu": "Bu"}[self.kind]
        if self.kind == "B" and self.fixed_U:
            base = "D"
        g = "" if self.kind != "C" or self.gate == "token" else f"{self.gate}"
        return f"{base}{self.r}{g}" + ("" if self.loops == 4 else f"-T{self.loops}")


# ------------------------------------------------------------------------------------------------ building blocks
class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        xf = _hi(x)
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.to(xf.dtype)).to(x.dtype)


def _hi(x):
    """float32 for half/bf16 tensors, unchanged for float32/float64 (fp64 unit tests stay fp64)."""
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def rope_cache(cfg: LMConfig, device, dtype=torch.float32):
    hd = cfg.head_dim
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2, device=device, dtype=torch.float64) / hd))
    t = torch.arange(cfg.max_len, device=device, dtype=torch.float64)
    f = torch.outer(t, inv)
    emb = torch.cat([f, f], -1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rot_half(x):
    a, b = x.chunk(2, -1)
    return torch.cat([-b, a], -1)


def apply_rope(x, cos, sin):           # x [B, H, n, hd]; cos/sin [n, hd]
    return x * cos.to(x.dtype) + _rot_half(x) * sin.to(x.dtype)


class Block(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        d, f = cfg.d, cfg.ffn
        self.cfg = cfg
        self.n1 = RMSNorm(d, cfg.norm_eps)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d, cfg.norm_eps)
        self.gu = nn.Linear(d, 2 * f, bias=False)
        self.down = nn.Linear(f, d, bias=False)

    def forward(self, x, cos, sin):
        B, n, d = x.shape
        H, hd = self.cfg.n_heads, self.cfg.head_dim
        q, k, v = self.qkv(self.n1(x)).view(B, n, 3, H, hd).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos[:n], sin[:n]), apply_rope(k, cos[:n], sin[:n])
        a = Fn.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous(), is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, n, d))
        g, u = self.gu(self.n2(x)).chunk(2, -1)
        return x + self.down(Fn.silu(g) * u)


class Stack(nn.Module):
    """F_θ: the shared loop body (6 blocks + shared boundary RMSNorm)."""

    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d, cfg.norm_eps)

    def forward(self, x, cos, sin):
        for blk in self.blocks:
            x = blk(x, cos, sin)
        return self.norm(x)


# ------------------------------------------------------------------------------------------------ orthonormal frames
def orth(W: torch.Tensor) -> torch.Tensor:
    """Sign-fixed thin QR (diag(R) ≥ 0): a smooth map onto column-orthonormal frames, float32."""
    Q, R = torch.linalg.qr(_hi(W) if W.dtype == torch.float64 else W.float())
    s = torch.sign(torch.diagonal(R))
    s = torch.where(s == 0, torch.ones_like(s), s)
    return Q * s


def haar_frame(d, r, gen: torch.Generator):
    G = torch.randn(d, r, generator=gen, dtype=torch.float64)
    return orth(G).float()


def split_mask(d, r, split="last", seed=0):
    """Boolean [d] mask of the r dynamic coordinates of the S architecture (True = updated at restricted boundaries)."""
    m = torch.zeros(d, dtype=torch.bool)
    if r == 0:
        return m
    if split == "last":
        m[d - r:] = True
    elif split == "first":
        m[:r] = True
    elif split == "interleave":
        idx = torch.linspace(0, d - 1, r).round().long() if r != d // 2 else torch.arange(1, d, 2)
        m[idx] = True
    elif split == "perm":
        g = torch.Generator().manual_seed(int(seed) + 7_000_003)
        m[torch.randperm(d, generator=g)[:r]] = True
    else:
        raise ValueError(split)
    assert int(m.sum()) == r
    return m


# ------------------------------------------------------------------------------------------------ the language model
class LoopLM(nn.Module):
    def __init__(self, cfg: LMConfig, arch: ArchConfig, seed: int = 0, iface_seed: int | None = None, U_init=None):
        """Backbone parameters come from a CPU generator seeded with ``seed`` in a fixed creation order that does
        not depend on ``arch`` (same seed => bit-identical backbone at init for every architecture). Interface /
        gate parameters use an independent generator (``iface_seed``, default seed + 1_000_003)."""
        super().__init__()
        self.cfg, self.arch = cfg, arch
        assert arch.kind in ("A", "B", "C", "D1", "D2", "D2c", "Bu", "S")
        if arch.kind != "A":
            assert arch.loops >= 2 and 0 <= arch.r <= cfg.d
        if arch.kind == "C":
            assert arch.gate in ("token", "const", "scale")
        self.emb = nn.Embedding(cfg.vocab, cfg.d)
        self.stack = Stack(cfg)
        self._init_backbone(seed)
        cos, sin = rope_cache(cfg, "cpu")
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        # interface ---------------------------------------------------------------------------------------------
        self.U_raw = None
        r = arch.r
        gi = torch.Generator().manual_seed(int(iface_seed if iface_seed is not None else seed + 1_000_003))
        if arch.kind not in ("A", "S") and r > 0 and not arch.identity_U:
            U0 = haar_frame(cfg.d, r, gi) if U_init is None else orth(torch.as_tensor(U_init, dtype=torch.float64)).float()
            self.U_raw = nn.Parameter(U0.clone(), requires_grad=not arch.fixed_U)
        if arch.kind == "C":
            if arch.gate == "token":
                self.Wg = nn.Parameter(torch.randn(r, 2 * r, generator=gi) * cfg.init_std)
                self.cg = nn.Parameter(torch.full((r,), float(arch.gate_init_c)))
            elif arch.gate == "const":
                self.cg = nn.Parameter(torch.full((r,), float(arch.gate_init_c)))
            else:  # scale: 2σ(A u + c) with A = 0, c = 0  =>  identity at init
                self.Ag = nn.Parameter(torch.zeros(r, r))
                self.cg = nn.Parameter(torch.zeros(r))
        self.stack_fn = self.stack          # may be replaced by a compiled version (same parameters)
        if arch.kind == "S":
            assert arch.split in ("last", "first", "interleave", "perm"), arch.split
            self.register_buffer("dyn_mask", split_mask(cfg.d, r, arch.split, arch.split_seed), persistent=False)

    def __setattr__(self, name, value):
        # stack_fn is an alias of self.stack (or its torch.compile wrapper): keep it out of _modules so that it never
        # appears in state_dict() / named_modules() twice.
        if name == "stack_fn":
            object.__setattr__(self, name, value)
        else:
            super().__setattr__(name, value)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # checkpoints written before the alias fix also carry duplicate "stack_fn.*" / "stack_fn._orig_mod.*" keys
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith("stack_fn.")}
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    # -------------------------------------------------------------------------------------------- init / params
    @torch.no_grad()
    def _init_backbone(self, seed):
        g = torch.Generator().manual_seed(int(seed))
        std = self.cfg.init_std
        out_std = std / math.sqrt(2 * self.cfg.n_layers)
        self.emb.weight.copy_(torch.randn(self.emb.weight.shape, generator=g) * std)
        for blk in self.stack.blocks:
            for name, lin in (("qkv", blk.qkv), ("o", blk.o), ("gu", blk.gu), ("down", blk.down)):
                s = out_std if name in ("o", "down") else std
                lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * s)
        # RMSNorm weights are ones (constructor)

    def backbone_parameters(self):
        return [p for n, p in self.named_parameters() if n.startswith(("emb.", "stack."))]

    def interface_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith(("emb.", "stack.")) and p.requires_grad]

    def U(self):
        if self.U_raw is None:
            return None
        return orth(self.U_raw)

    @torch.no_grad()
    def retract_(self):
        """Ũ ← QR(Ũ): keeps the raw frame orthonormal (QR is computed in the forward anyway)."""
        if self.U_raw is not None and self.U_raw.requires_grad:
            self.U_raw.copy_(orth(self.U_raw))

    # -------------------------------------------------------------------------------------------- the loops
    def F(self, x):
        return self.stack_fn(x, self.cos, self.sin)

    def _gate(self, z, u):
        a = self.arch
        if a.gate == "token":
            g = torch.sigmoid(torch.cat([z, u], -1) @ self.Wg.to(u.dtype).t() + self.cg.to(u.dtype))
            return (1 - g) * z + g * u, g
        if a.gate == "const":
            g = torch.sigmoid(self.cg.to(u.dtype)).expand_as(u)
            return (1 - g) * z + g * u, g
        s = 2 * torch.sigmoid(u @ self.Ag.to(u.dtype).t() + self.cg.to(u.dtype))
        return s * u, s

    def hidden(self, ids, z_hook=None, trace=False, bhook=None):
        """Returns (final post-norm hidden [B,n,d], trace dict or None).

        z_hook(t, z, info) -> z : optional intervention on the dynamic state z_{t+1} produced at recurrent boundary
        t (t = 1: state passed into loop 3; t = 2: into loop 4 for T = 4). ``info`` holds u, b, y and the gate.
        bhook(t, x, info) -> x : (v4) intervention on the full d-dim state x passed into loop t + 2, for every kind
        except C; info = {"x_prev": state read by the loop that produced y, "y": F output, "b": first-loop output}.
        """
        a = self.arch
        if bhook is not None or a.kind in ("D2c", "Bu", "S"):
            assert z_hook is None, "z_hook is a v3 interface; use bhook with the v4 kinds"
            return self._hidden_v4(ids, bhook, trace)
        tr = {} if trace else None
        e = self.emb(ids)
        if a.kind == "A":
            h = e
            for t in range(1, a.loops + 1):
                hn = self.F(h)
                if trace:
                    tr[f"h{t}"] = hn.detach()
                h = hn
            return h, tr
        b = self.F(e)
        if trace:
            tr["h1"] = b.detach()
        U = self.U()
        r = a.r
        z = None
        x = b
        for t in range(1, a.loops):
            y = self.F(x)
            if trace:
                tr[f"h{t + 1}"] = y.detach()
            if t == a.loops - 1:
                return y, tr
            if a.identity_U:
                x = y                                   # r = d, U = I: exact standard recurrence
                continue
            if r == 0:
                x = b                                   # static-only (== 2-loop model)
                continue
            with torch.autocast("cuda", enabled=False):
                bf, yf = _hi(b), _hi(y)
                U = U.to(bf.dtype)
                u = (yf @ U) if a.kind == "D1" else ((yf - bf) @ U)
                info = {"u": u}
                if a.kind == "C":
                    z_prev = torch.zeros_like(u) if z is None else z
                    z, g = self._gate(z_prev, u)
                    info["g"] = g
                else:
                    z = u
                if z_hook is not None:
                    z = z_hook(t, z, info)
                if trace:
                    tr[f"u{t}"] = u.detach()
                    tr[f"z{t}"] = z.detach()
                    if "g" in info:
                        tr[f"g{t}"] = info["g"].detach()
                if a.kind == "D2":
                    x = z @ U.t()
                else:
                    x = bf + z @ U.t()
        raise AssertionError("unreachable")

    # -------------------------------------------------------------------------------------------- v4 path
    def boundary(self, x, y, b, U=None):
        """State passed to the next loop at a restricted boundary (kind-specific). x: state read by the loop that
        produced y; b: first-loop output (anchor); U: the frame (computed once per forward, as in the v3 path).
        Interface arithmetic in float32 outside autocast (as in v3)."""
        a = self.arch
        if a.kind == "A" or a.identity_U:
            return y
        if a.kind == "S":
            d, r = self.cfg.d, a.r
            if r == 0:                                  # static-only: the state never changes (== b)
                return x
            if r == d:                                  # every channel recurs: exactly the standard loop
                return y
            if a.split == "last":
                return torch.cat([x[..., :d - r], y[..., d - r:]], -1)
            if a.split == "first":
                return torch.cat([y[..., :r], x[..., r:]], -1)
            return torch.where(self.dyn_mask, y, x)
        if a.r == 0:
            return b if a.kind in ("B", "D1", "D2", "D2c") else x     # Bu with r = 0 keeps x (== b)
        with torch.autocast("cuda", enabled=False):
            U = self.U() if U is None else U
            xf, yf, bf = _hi(x), _hi(y), _hi(b)
            U = U.to(yf.dtype)
            if a.kind == "B":
                return bf + ((yf - bf) @ U) @ U.t()
            if a.kind == "Bu":
                return xf + ((yf - xf) @ U) @ U.t()
            if a.kind == "D1":
                return bf + (yf @ U) @ U.t()
            if a.kind == "D2":                          # legacy v3 behaviour (PILOT_V3_ERRATA.md)
                return ((yf - bf) @ U) @ U.t()
            if a.kind == "D2c":
                return (yf @ U) @ U.t()
        raise ValueError(f"boundary not defined for kind {a.kind}")

    def _hidden_v4(self, ids, bhook=None, trace=False):
        a = self.arch
        assert a.kind != "C", "the v4 path does not implement gates"
        tr = {} if trace else None
        e = self.emb(ids)
        if a.kind == "A":
            h, b = e, None
            for t in range(1, a.loops + 1):
                y = self.F(h)
                if trace:
                    tr[f"h{t}"] = y.detach()
                if t == 1:
                    b = y
                if bhook is not None and 2 <= t <= a.loops - 1:
                    y = bhook(t - 1, y, {"x_prev": h, "y": y, "b": b})
                    if trace:
                        tr[f"x{t - 1}"] = y.detach()
                h = y
            return h, tr
        b = self.F(e)
        if trace:
            tr["h1"] = b.detach()
        U = self.U() if (self.U_raw is not None and a.r > 0) else None
        x = b
        for t in range(1, a.loops):
            y = self.F(x)
            if trace:
                tr[f"h{t + 1}"] = y.detach()
            if t == a.loops - 1:
                return y, tr
            xn = self.boundary(x, y, b, U)
            if bhook is not None:
                xn = bhook(t, xn, {"x_prev": x, "y": y, "b": b})
            if trace:
                tr[f"x{t}"] = xn.detach()
            x = xn
        raise AssertionError("unreachable")

    def logits(self, h):
        return h @ self.emb.weight.t()

    def forward(self, ids, labels=None, z_hook=None, trace=False, reduction="mean", bhook=None):
        h, tr = self.hidden(ids, z_hook=z_hook, trace=trace, bhook=bhook)
        lg = self.logits(h)
        if labels is None:
            return lg, tr
        loss = Fn.cross_entropy(_hi(lg).reshape(-1, lg.shape[-1]), labels.reshape(-1), ignore_index=-100, reduction=reduction)
        return loss, lg, tr

    def describe(self):
        return {"lm": asdict(self.cfg), "arch": asdict(self.arch), "name": self.arch.name()}
