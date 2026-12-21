"""Fig 1 (v5): standard recurrence vs soft injection vs hard partial recurrence, and the boundary rules of every family
compared in Pilot v5 (vector schematic; no data)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "v5"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
INK, MUTED = "#1f2328", "#59636e"
F_COL, ST_COL, DYN_COL, STATIC_COL, BD_COL, SOFT_COL = "#dbe7f5", "#ededed", "#fde2c8", "#d9d9d9", "#fff4d6", "#e8dcf5"


def box(ax, x, y, w, h, text, fc, fs=9):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=INK,
                                lw=1.0))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK)


def arrow(ax, p, q, color=INK, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color=color, lw=1.1, ls=ls, shrinkA=2, shrinkB=2))


fig = plt.figure(figsize=(11.5, 8.2))
# (a) loop chain
ax = fig.add_axes([0.01, 0.74, 0.98, 0.25])
ax.set_xlim(0, 15.2)
ax.set_ylim(0, 2.2)
ax.axis("off")
ax.text(0.05, 2.05, "(a) One shared block stack F_θ called 4 times; families differ only at the two intermediate boundaries",
        fontsize=10, weight="bold", color=INK)
xs = [0.8, 2.7, 4.6, 6.3, 8.0, 9.7, 11.4, 14.2]
YC = 1.3
box(ax, xs[0], YC, 1.1, 0.6, "Emb\ne", ST_COL)
for i, lab in ((1, "F_θ (1)"), (2, "F_θ (2)"), (4, "F_θ (3)"), (6, "F_θ (4)")):
    box(ax, xs[i], YC, 1.2, 0.6, lab, F_COL)
box(ax, xs[3], YC, 1.1, 0.6, "boundary 1", BD_COL, fs=8)
box(ax, xs[5], YC, 1.1, 0.6, "boundary 2", BD_COL, fs=8)
box(ax, xs[7], YC, 1.1, 0.6, "LM head", ST_COL)
for a, b in zip(xs[:6], xs[1:7]):
    arrow(ax, (a + 0.58, YC), (b - 0.58, YC))
arrow(ax, (xs[6] + 0.6, YC), (xs[7] - 0.55, YC))
for x, t in (((xs[1] + xs[2]) / 2, "b = F(e)"), ((xs[2] + xs[3]) / 2, "y₁"), ((xs[3] + xs[4]) / 2, "x₁"),
             ((xs[4] + xs[5]) / 2, "y₂"), ((xs[5] + xs[6]) / 2, "x₂")):
    ax.text(x, YC + 0.36, t, ha="center", fontsize=8, color=MUTED)
ax.add_patch(FancyArrowPatch(((xs[1] + xs[2]) / 2, YC - 0.34), (xs[3], YC - 0.34), connectionstyle="arc3,rad=0.15", arrowstyle="-|>",
                             mutation_scale=8, color=MUTED, lw=0.9, ls="--"))
ax.add_patch(FancyArrowPatch(((xs[1] + xs[2]) / 2, YC - 0.36), (xs[5], YC - 0.36), connectionstyle="arc3,rad=0.12", arrowstyle="-|>",
                             mutation_scale=8, color=MUTED, lw=0.9, ls="--"))
ax.text(7.6, 0.02, "anchor b (dashed) is available at both boundaries; first and last calls are full width; 35.66M "
        "parameters + interface", ha="center", fontsize=8, color=MUTED)

# (b) three paradigms
ax = fig.add_axes([0.01, 0.47, 0.98, 0.26])
ax.set_xlim(0, 15.2)
ax.set_ylim(0, 2.6)
ax.axis("off")
ax.text(0.05, 2.45, "(b) What reaches the next call at a boundary (one token, d = 512 channels)", fontsize=10,
        weight="bold", color=INK)
cols = [(0.4, "Standard recurrence (A4)", "x' = y", [(DYN_COL, 1.0, "y (all channels)")]),
        (5.4, "Soft injection / mixing (R, H)", "x' = a⊙y + c⊙b   or   (1−g)·b + g·y",
         [(SOFT_COL, 1.0, "continuous mix of y and b in every channel")]),
        (10.4, "Hard partial recurrence (S256)", "x' = (1−M)⊙b + M⊙y,  M ∈ {0,1}^d",
         [(STATIC_COL, 0.5, "b (static)"), (DYN_COL, 0.5, "y (dynamic)")])]
for x0, title, rule, segs in cols:
    ax.text(x0, 1.95, title, fontsize=9.5, weight="bold", color=INK)
    ax.text(x0, 1.55, rule, fontsize=8.5, color=INK, family="DejaVu Sans Mono")
    xx = x0
    for fc, frac, lab in segs:
        ax.add_patch(Rectangle((xx, 0.6), 4.4 * frac, 0.5, fc=fc, ec=INK, lw=0.8))
        ax.text(xx + 2.2 * frac, 0.85, lab, ha="center", va="center", fontsize=8)
        xx += 4.4 * frac
ax.text(0.4, 0.15, "S256 is the point a = M, c = 1 − M of the channel-wise family (R3), and g = M of the soft family (H); "
        "these are identities, not findings (bitwise-equal forwards, PILOT_V5_MODEL_AUDIT.md §4).", fontsize=8,
        color=MUTED)

# (c) rule table
ax = fig.add_axes([0.01, 0.01, 0.98, 0.45])
ax.set_xlim(0, 15.2)
ax.set_ylim(0, 8.2)
ax.axis("off")
ax.text(0.05, 8.0, "(c) Boundary rules tested (t = boundary 1, 2; δ = y − x)", fontsize=10, weight="bold", color=INK)
rows = [("A4", "x' = y", "0"),
        ("S256 (O100)", "x' = (1−M)⊙b + M⊙y", "0"),
        ("R1 / R2 / R6 (scalar)", "x' = y + α·s,  s ∈ {b, e, e/rms(e)};  α fixed or learned (init 0)", "0 / 1"),
        ("R3 / R6c (channel)", "x' = a⊙y + c⊙s  (init a = 1, c = 0)", "1,024"),
        ("R5 (dense)", "x' = y + ΔW_y y + W_b b  (= W_y y + W_b b, init W_y = I, W_b = 0)", "524,288"),
        ("R7 (history)", "x' = y + Σ_j B_j (h_{t−j} − y),  window w ∈ {1, 2}", "2 / 512–1,024"),
        ("H anchor / residual", "x' = (1−g)·b + g·y   |   x' = (1−g)·x + g·y;  g fixed, learned, random-pair, bimodal", "0–512"),
        ("H energy / HR-rect", "x' = x + α δ,  α = ‖M⊙δ‖/‖δ‖ per token, calibrated, √½, or RLT η = (1/3, 1/2)", "0"),
        ("O_ρ (overlap)", "M₂ shares a fraction ρ of M₁'s channels; carry-over (x) or anchor-reset (b)", "0"),
        ("RM (random masks)", "fresh random M per step (shared or independent per boundary) or 4-cycle; eval: 4 fixed masks", "0")]
y = 7.35
ax.text(0.2, y, "family", fontsize=8.5, color=MUTED)
ax.text(3.6, y, "boundary rule", fontsize=8.5, color=MUTED)
ax.text(13.3, y, "extra params", fontsize=8.5, color=MUTED)
for name, rule, extra in rows:
    y -= 0.7
    ax.text(0.2, y, name, fontsize=8.8, color=INK, va="center", weight="bold" if name.startswith("S256") else "normal")
    ax.text(3.6, y, rule, fontsize=8.3, color=INK, family="DejaVu Sans Mono", va="center")
    ax.text(13.3, y, extra, fontsize=8.5, color=INK, va="center")
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig01_architectures.{ext}", dpi=220)
print("wrote fig01_architectures")
