"""Pilot v2 figures 1–8 (CPU). PDF + 300-dpi PNG into figures/v2/. A figure whose analysis file is missing is skipped
(printed). Same visual system as v1 (fixed categorical slots, recessive grid, one y-scale per panel).

  scripts/slurm/submit_v2.sh --cpu --name figures --time 00:15:00 -- scripts/v2_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import PowerNorm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank.common import FIG2, RES2  # noqa: E402

AN = RES2 / "explore" / "analysis"
CONF = RES2 / "confirm" / "analysis"
# validated categorical slots (fixed order, never cycled)
S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FAM = {"M0": S[0], "PCA": S[0], "M1": S[6], "M2g": S[3], "M2d": S[1], "M3a": S[2], "M3": S[7], "v1": S[5]}
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 1.6, "lines.markersize": 4.5, "savefig.bbox": "tight", "pdf.fonttype": 42})
MADE, SKIPPED = [], []


def save(fig, name):
    FIG2.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG2 / f"{name}.pdf")
    fig.savefig(FIG2 / f"{name}.png", dpi=300)
    plt.close(fig)
    MADE.append(name)


def jload(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


# ----------------------------------------------------------------------------------------------------- Figure 1
def fig1():
    st = jload(AN / "stage8.json")
    if st is None:
        SKIPPED.append("fig1")
        return
    t = pd.DataFrame(st["table"])
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.4), gridspec_kw={"width_ratios": [2.1, 1]})
    show = [("G2", "random projection  x + Pδ", S[0]), ("G4", "orthogonal part only  x + ε", S[7]),
            ("G5", "aδ + random ⟂ noise, ‖·‖ = ‖ε‖", S[2]), ("G3", "parallel part only  x + aδ", S[3]),
            ("G7", "energy-matched parallel  x + √a δ", S[6])]
    for c, lab, col in show:
        q = t[t.cond == c].sort_values("rank")
        ax.plot(q["rank"], q.dnll, "-o", color=col, label=lab, ms=3.5)
        ax.fill_between(q["rank"], q.lo, q.hi, color=col, alpha=0.15, lw=0)
    E = st["E"]
    ax.plot(E["ranks"], E["pred"], "--", color=INK2, lw=1.2, label=f"grid prediction of G2 (held-out R² {E['explained_fraction_heldout']:.2f})")
    ax.axvline(1024, color=INK2, lw=0.8, ls=":")
    ax.text(1034, ax.get_ylim()[1] * 0.93, "d/2", color=INK2, fontsize=7.5)
    w = st["worst"]["point_rank"]
    ax.annotate(f"worst G2: r = {w}", xy=(w, t[(t.cond == "G2") & (t['rank'] == w)].dnll.iloc[0]), xytext=(1350, 0.62),
                arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.7}, fontsize=7.5, color=INK)
    ax.axhline(st["G1"]["diff"], color=INK2, lw=0.8)
    ax.text(1700, st["G1"]["diff"] + 0.015, "skip loop-2 update (= 3 loops)", color=INK2, fontsize=7)
    ax.set_xlabel("rank r of the Haar projection at b1 (d = 2048)")
    ax.set_ylabel("ΔNLL vs full 4 loops (nats/token, dev2)")
    ax.set_xlim(0, 2048)
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title("a  damage of a random projection is carried by its orthogonal error", loc="left", fontsize=9)
    g2 = t[t.cond == "G2"].sort_values("rank")
    ax2.plot(g2["rank"], g2["a"], "-o", color=S[0], ms=3, label="mean a = ‖Pδ‖²/‖δ‖²")
    ax2.plot(g2["rank"], g2["eps_rel2"], "-s", color=S[7], ms=3, label="mean ‖ε‖²/‖δ‖²")
    rr = np.linspace(0, 2048, 200)
    ax2.plot(rr, rr / 2048 * (1 - rr / 2048), ":", color=INK2, lw=1, label="theory a(1−a), a = r/d")
    ax2.set_xlabel("rank r")
    ax2.set_ylabel("fraction of ‖δ‖²")
    ax2.set_xlim(0, 2048)
    ax2.legend(fontsize=7, loc="upper left")
    ax2.set_title("b  measured decomposition", loc="left", fontsize=9)
    fig.tight_layout()
    save(fig, "fig1_random_rank_damage")


# ----------------------------------------------------------------------------------------------------- Figure 2
def fig2():
    st = jload(AN / "stage8.json")
    if st is None:
        SKIPPED.append("fig2")
        return
    A = [0, 0.25, 0.5, 0.75, 1.0]
    B = [0, 0.1, 0.25, 0.5, 0.75, 1.0]
    Z = np.array([[st["E"]["grid_dnll"][f"a{a}_b{b}"] for a in A] for b in B])
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    im = ax.imshow(np.clip(Z, 1e-4, None), origin="lower", cmap="Blues", norm=PowerNorm(0.35, vmin=0, vmax=Z.max()),
                   extent=(-0.125, 1.125, -0.5, len(B) - 0.5), aspect="auto")
    for i, b in enumerate(B):
        for j, a in enumerate(A):
            v = Z[i, j]
            ax.text(a, i, f"{v:.3f}" if abs(v) < 1 else f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.6 else INK)
    ax.set_xticks(A)
    ax.set_yticks(range(len(B)))
    ax.set_yticklabels([str(b) for b in B])
    ax.set_xlabel("α (parallel coefficient: x + αδ)")
    ax.set_ylabel("β (orthogonal noise: + β‖δ‖ĝ, ĝ ⟂ δ)")
    # Haar projection coordinates (a, sqrt(eps_rel2)) mapped onto the β row index by interpolation
    co = np.array(st["E"]["coords_a_beta"])
    yi = np.interp(co[:, 1], B, range(len(B)))
    ax.plot(co[:, 0], yi, "-o", color=S[7], ms=3.5, lw=1.2, label="Haar G2 coordinates (r = 32 … 2016)")
    for (x, y), r in zip(zip(co[:, 0], yi), st["E"]["ranks"]):
        if r in (128, 512, 768, 1024, 1536):
            ax.annotate(str(r), (x, y), xytext=(4, 4), textcoords="offset points", fontsize=6.5, color=INK)
    ax.grid(False)
    ax.legend(fontsize=7, loc="upper right")
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label("ΔNLL vs full (dev2, b1)")
    ax.set_title("Parallel vs orthogonal perturbation of the loop-2 update", loc="left", fontsize=9)
    fig.tight_layout()
    save(fig, "fig2_parallel_orthogonal_heatmap")


# ----------------------------------------------------------------------------------------------------- Figure 3
def fig3():
    s7, s9 = jload(AN / "stage7.json"), jload(AN / "stage9.json")
    if s7 is None or s9 is None:
        SKIPPED.append("fig3")
        return
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6), gridspec_kw={"width_ratios": [1, 2.0]})
    tb = s7["table"]
    L = [1, 2, 3, 4]
    nll = [tb[f"BASE|full{t}"]["nll"] for t in L]
    ax.plot(L, nll, "-o", color=S[0])
    for t, v in zip(L, nll):
        ax.annotate(f"{v:.3f}", (t, v), xytext=(4, 4), textcoords="offset points", fontsize=7, color=INK)
    g = s7["marginal_gains"]
    ax.text(2.1, 3.1, f"gain 1→2: {g['g2']['diff']:.3f}\ngain 2→3: {g['g3']['diff']:.3f}\ngain 3→4: {g['g4']['diff']:.3f}",
            fontsize=7.5, color=INK)
    ax.set_xticks(L)
    ax.set_xlabel("loops executed")
    ax.set_ylabel("NLL (dev2)")
    ax.set_title("a  effective depth", loc="left", fontsize=9)
    rows = [("zero update", s9["zero"], None)]
    names = {"scal0.25": "scalar α=0.25", "scal0.5": "scalar α=0.5", "pca_r128": "PCA r128", "pca_r512": "PCA r512",
             "rand_r128_s0": "Haar r128 (s0)", "rand_r512_s0": "Haar r512 (s0)", "v1_r128_cpca_big": "v1 learned r128"}
    for k, lab in names.items():
        m = s9["methods"].get(k)
        if m:
            rows.append((lab, m["I"], m.get("upd", {}).get("I")))
    y = np.arange(len(rows))[::-1]
    for yy, (lab, I, Iu) in zip(y, rows):
        ax2.errorbar(I["I"], yy + 0.12, xerr=[[I["I"] - I["I_lo"]], [I["I_hi"] - I["I"]]], fmt="o", color=S[0],
                     ms=4, capsize=2, label="bottleneck definition (pre-registered)" if yy == y[0] else None)
        if Iu:
            ax2.errorbar(Iu["I"], yy - 0.12, xerr=[[Iu["I"] - Iu["I_lo"]], [Iu["I_hi"] - Iu["I"]]], fmt="s", color=S[1],
                         ms=4, capsize=2, label="update-projection definition (v1, secondary)" if lab == "PCA r128" else None)
    ax2.axvline(0, color=INK2, lw=0.8)
    ax2.set_yticks(y)
    ax2.set_yticklabels([r[0] for r in rows])
    ax2.set_xlabel("interaction I = L11 − L10 − L01 + L00 (nats/token, dev2; >0 super-additive)")
    ax2.legend(fontsize=7, loc="lower right")
    ax2.set_title("b  non-additivity of compressing b1 and b2", loc="left", fontsize=9)
    fig.tight_layout()
    save(fig, "fig3_depth_nonadditivity")


def main():
    for f in (fig1, fig2, fig3):
        try:
            f()
        except Exception as e:  # a figure failure must not hide the others
            SKIPPED.append(f"{f.__name__} ERROR {type(e).__name__}: {e}")
    print("made", MADE)
    print("skipped", SKIPPED)


if __name__ == "__main__":
    main()
