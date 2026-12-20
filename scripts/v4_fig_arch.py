"""Fig 1 (v4): the loop chain and the boundary rules compared in Pilot v4 (vector; no data)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "v4"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
INK, MUTED = "#1f2328", "#59636e"
F_COL, ST_COL, DYN_COL, STATIC_COL, BD_COL = "#dbe7f5", "#ededed", "#fde2c8", "#d9d9d9", "#fff4d6"


def box(ax, x, y, w, h, text, fc, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=INK, lw=1.0))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, weight="bold" if bold else "normal")


def arrow(ax, p, q, color=INK, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color=color, lw=1.1, ls=ls, shrinkA=2, shrinkB=2))


fig = plt.figure(figsize=(11.5, 6.4))
ax = fig.add_axes([0.01, 0.62, 0.98, 0.36])
ax.set_xlim(0, 15.2)
ax.set_ylim(0, 2.2)
ax.axis("off")
ax.text(0.05, 2.05, "(a) Four calls of one shared block stack F_θ; architectures differ only at the two restricted boundaries",
        fontsize=10, weight="bold", color=INK)
xs = [0.8, 2.7, 4.6, 6.3, 8.0, 9.7, 11.4, 13.2, 14.6]
box(ax, xs[0], 1.0, 1.1, 0.6, "Emb\ne", ST_COL)
box(ax, xs[1], 1.0, 1.2, 0.6, "F_θ (1)", F_COL)
box(ax, xs[2], 1.0, 1.2, 0.6, "F_θ (2)", F_COL)
box(ax, xs[3], 1.0, 1.1, 0.6, "boundary 1", BD_COL, fs=8)
box(ax, xs[4], 1.0, 1.2, 0.6, "F_θ (3)", F_COL)
box(ax, xs[5], 1.0, 1.1, 0.6, "boundary 2", BD_COL, fs=8)
box(ax, xs[6], 1.0, 1.2, 0.6, "F_θ (4)", F_COL)
box(ax, xs[8] - 0.4, 1.0, 1.0, 0.6, "LM head", ST_COL)
for a, b in zip(xs[:7], xs[1:7]):
    arrow(ax, (a + 0.58, 1.0), (b - 0.58, 1.0))
arrow(ax, (xs[6] + 0.6, 1.0), (xs[8] - 0.9, 1.0))
ax.text((xs[1] + xs[2]) / 2, 1.18, "b = h₁", ha="center", fontsize=8, color=MUTED)
ax.text((xs[2] + xs[3]) / 2, 1.18, "y", ha="center", fontsize=8, color=MUTED)
ax.text((xs[3] + xs[4]) / 2, 1.18, "x₁", ha="center", fontsize=8, color=MUTED)
ax.text((xs[4] + xs[5]) / 2, 1.18, "y", ha="center", fontsize=8, color=MUTED)
ax.text((xs[5] + xs[6]) / 2, 1.18, "x₂", ha="center", fontsize=8, color=MUTED)
ax.text(7.6, 0.25, "first and last calls are always full-width; every model runs the same 4 calls (24 effective layers, "
        "35.66M parameters + interface)", ha="center", fontsize=8, color=MUTED)

ax = fig.add_axes([0.01, 0.02, 0.98, 0.58])
ax.set_xlim(0, 15.2)
ax.set_ylim(0, 7.4)
ax.axis("off")
ax.text(0.05, 7.2, "(b) Boundary rules  (x: state read by the previous call, y: its output, b: first-call output; "
        "P = UUᵀ, U = QR(Ũ) ∈ ℝ^{d×r})", fontsize=10, weight="bold", color=INK)
rows = [("A4", "x_next = y", "all d channels recur (standard looped LM)", 0),
        ("B_r  (v3, anchor form)", "x_next = b + P(y − b)", "learned r-dim subspace recurs; complement frozen at b", r"+d·r params"),
        ("Bu_r  (update form)", "x_next = x + P(y − x)", "identical function to B_r (projector identity); stores d values", r"+d·r params"),
        ("D_r", "x_next = b + P(y − b),  U fixed Haar", "random fixed subspace", "0 trainable"),
        ("S_r  (new)", "x_next = concat(x[:d−r], y[d−r:])", "fixed coordinate split: last r channels recur", "0 params"),
        ("D1_r / D2_r legacy / D2c_r", "b + Py  /  P(y − b)  /  Py", "anchor ablations (v3 D2 was P(y − b): erratum)", r"+d·r params")]
y = 6.45
ax.text(0.2, y + 0.35, "architecture", fontsize=8.5, color=MUTED)
ax.text(3.6, y + 0.35, "boundary rule", fontsize=8.5, color=MUTED)
ax.text(8.0, y + 0.35, "meaning", fontsize=8.5, color=MUTED)
ax.text(13.3, y + 0.35, "interface", fontsize=8.5, color=MUTED)
for name, rule, meaning, extra in rows:
    y -= 0.95
    ax.text(0.2, y, name, fontsize=9, color=INK, weight="bold" if name.startswith("S_r") else "normal", va="center")
    ax.text(3.6, y, rule, fontsize=9, color=INK, family="DejaVu Sans Mono", va="center")
    ax.text(8.0, y, meaning, fontsize=8.5, color=INK, va="center")
    ax.text(13.3, y, extra, fontsize=8.5, color=INK, va="center")
# channel bar for S_256
yb = 0.3
ax.text(0.2, yb + 0.16, "S₂₅₆ state at a restricted boundary:", fontsize=8.5, color=INK, va="center")
ax.add_patch(Rectangle((4.2, yb), 4.0, 0.34, fc=STATIC_COL, ec=INK, lw=0.8))
ax.add_patch(Rectangle((8.2, yb), 4.0, 0.34, fc=DYN_COL, ec=INK, lw=0.8))
ax.text(6.2, yb + 0.17, "channels 0..255: kept from x (static)", ha="center", va="center", fontsize=8)
ax.text(10.2, yb + 0.17, "channels 256..511: taken from y (dynamic)", ha="center", va="center", fontsize=8)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig01_architectures.{ext}", dpi=200)
print("wrote fig01_architectures")
