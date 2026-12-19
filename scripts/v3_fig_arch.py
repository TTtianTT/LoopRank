"""Fig 1: LoopRank architecture (vector). Standard looped LM (A4) vs static anchor + low-rank dynamic state (B/C)."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "v3"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
INK, MUTED = "#1f2328", "#59636e"
F_COL, ST_COL, DYN_COL, GATE_COL = "#dbe7f5", "#e8e8e8", "#fde2c8", "#d9f0dc"


def box(ax, x, y, w, h, text, fc, ec=INK, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=1.0))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, weight="bold" if bold else "normal")


def arrow(ax, p, q, color=INK, ls="-", lw=1.1, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.0), gridspec_kw={"height_ratios": [1, 1.55]})
# ------------------------------------------------------------------ (a) standard looped Transformer
ax = axes[0]
ax.set_xlim(0, 15.0)
ax.set_ylim(0, 2.2)
ax.axis("off")
ax.text(0.05, 2.05, "(a) Standard looped LM (A_T): the full d-dim state is carried between loops", fontsize=10, weight="bold", color=INK)
xs = [1.0, 3.4, 6.2, 9.0, 11.8, 14.2]
box(ax, xs[0], 1.0, 1.3, 0.6, "Emb(x)\ne ∈ ℝ^d", ST_COL)
for i, t in enumerate(range(1, 5)):
    box(ax, xs[i + 1], 1.0, 1.4, 0.6, f"F_θ  (loop {t})", F_COL)
    arrow(ax, (xs[i] + (0.65 if i == 0 else 0.7), 1.0), (xs[i + 1] - 0.7, 1.0))
    ax.text((xs[i] + xs[i + 1]) / 2 + (0.0 if i else -0.05), 1.18, "h₀" if i == 0 else f"h{'₁₂₃'[i - 1]} (d)", ha="center", fontsize=8, color=MUTED)
box(ax, xs[5], 1.0, 1.0, 0.6, "LM head\n(tied)", ST_COL)
arrow(ax, (xs[4] + 0.7, 1.0), (xs[5] - 0.5, 1.0))
ax.text(7.5, 0.25, "F_θ = 6 shared pre-norm blocks (causal attention, SwiGLU) + shared boundary RMSNorm; identical parameters in every loop",
        ha="center", fontsize=8, color=MUTED)
# ------------------------------------------------------------------ (b) static anchor + low-rank state
ax = axes[1]
ax.set_xlim(0, 15.0)
ax.set_ylim(-0.75, 3.6)
ax.axis("off")
ax.text(0.05, 3.42, "(b) LoopRank (B_r / C_r): static anchor b (d) + low-rank dynamic state z (r ≪ d), true closed loop, T = 4",
        fontsize=10, weight="bold", color=INK)
box(ax, 0.8, 2.3, 1.2, 0.6, "Emb(x)", ST_COL)
box(ax, 2.5, 2.3, 1.3, 0.6, "F_θ (loop 1)", F_COL)
arrow(ax, (1.4, 2.3), (1.85, 2.3))
box(ax, 4.0, 2.3, 1.2, 0.6, "b = h₁\n(static, d)", ST_COL, bold=True)
arrow(ax, (3.15, 2.3), (3.4, 2.3))
ax.plot([4.6, 14.4], [3.0, 3.0], color=MUTED, lw=1.0, ls="--")
arrow(ax, (4.0, 2.6), (4.6, 3.0), color=MUTED, ls="--")
ax.text(14.4, 3.08, "anchor b re-used at every boundary", ha="right", fontsize=8, color=MUTED)
cols = [(5.6, "loop 2"), (9.3, "loop 3"), (13.0, "loop 4")]
for x, lab in cols:
    box(ax, x, 2.3, 1.3, 0.6, f"F_θ ({lab})", F_COL)
arrow(ax, (4.6, 2.3), (4.95, 2.3))
for j in range(2):
    x = cols[j][0]
    xn = cols[j + 1][0]
    box(ax, x + 0.6, 1.2, 1.5, 0.55, "u = Uᵀ(y − b)", DYN_COL, fs=8)
    arrow(ax, (x + 0.1, 2.0), (x + 0.45, 1.48))
    box(ax, x + 2.0, 0.2, 1.75, 0.6, "z ← (1−g)⊙z + g⊙u\ng = σ(W_g[z;u] + c)", GATE_COL, fs=7)
    arrow(ax, (x + 0.95, 0.92), (x + 1.5, 0.5))
    box(ax, xn - 1.3, 1.2, 1.2, 0.55, "x = b + U z", DYN_COL, fs=8)
    arrow(ax, (x + 2.55, 0.5), (xn - 1.5, 0.92))
    arrow(ax, (xn - 1.3, 1.48), (xn - 0.5, 2.0))
    arrow(ax, (xn - 1.3, 3.0), (xn - 1.3, 1.48), color=MUTED, ls="--")
    ax.text(x + 2.95, 0.84, "z ∈ ℝ^r", ha="left", fontsize=8, color="#b5560b", weight="bold")
arrow(ax, (cols[0][0] + 2.88, 0.2), (cols[1][0] + 1.12, 0.2), color="#b5560b", ls=":", lw=1.2)
ax.text((cols[0][0] + cols[1][0]) / 2 + 2.0, 0.3, "z_t carried (C only)", ha="center", fontsize=7, color="#b5560b")
box(ax, 14.65, 1.2, 0.5, 1.0, "LM\nhead", ST_COL, fs=7)
arrow(ax, (13.65, 2.1), (14.55, 1.72))
ax.text(0.05, 1.0, "U ∈ ℝ^(d×r), UᵀU = I\n(QR-parametrised, shared\nacross tokens, samples, loops;\nD: U frozen, Haar-random)\nB: z ← u (no gate)",
        fontsize=8, color=INK, va="center")
ax.text(0.05, -0.6, "Carried between loops per token: b (d values) + z (r values) = d + r.  Dynamic-state compression is not memory compression.",
        fontsize=8, color=MUTED)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig1_architecture.{ext}", dpi=200)
print("ok")
