"""Figures 1–8 (CPU). PDF + 300-dpi PNG into figures/v1/. A figure (or panel) whose experiment has no result
file is NOT drawn; the script prints which ones were skipped.
  scripts/slurm/submit.sh --cpu --name figures --time 00:15:00 -- scripts/make_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank.common import FIG, RES  # noqa: E402

# one colour + marker per method family (fixed, never cycled; validated categorical slots 1,2,3,7,4)
C = {"PCA": "#257de0", "Random": "#f47230", "Functional": "#00b894", "Learned": "#6a4ce2", "Other": "#f2a600",
     "Full": "#191919", "Static": "#666666", "Readout3": "#999999"}
M = {"PCA": "o", "Random": "s", "Functional": "^", "Learned": "D", "Other": "v"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 1.6, "lines.markersize": 4.5, "savefig.bbox": "tight", "pdf.fonttype": 42})
SKIPPED, MADE = [], []
S1 = RES / "stage1"
EXP = RES / "explore"
CONF = RES / "confirm"


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=300)
    plt.close(fig)
    MADE.append(name)


def load(p):
    return pd.read_csv(p) if Path(p).exists() else None


def rank_axis(ax, ranks=(8, 16, 32, 64, 128, 256, 512, 1024, 2048)):
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(ranks))
    ax.set_xticklabels([str(r) for r in ranks])
    ax.minorticks_off()


def series(s, method, col="dnll", fam="S4", pos="b12"):
    q = s[(s.family == fam) & (s.method == method) & (s.pos == pos)]
    if "seed" in q and q.seed.notna().any():
        q = q[(q.seed == 0) | q.seed.isna()]
    q = q[q["rank"] <= 1024].sort_values("rank")
    return q["rank"].values, q[col].values, q.get(col + "_lo", pd.Series(np.nan, index=q.index)).values, \
        q.get(col + "_hi", pd.Series(np.nan, index=q.index)).values


def rand_band(s, col, fam="S4", method="bn_rand", pos="b12"):
    q = s[(s.family == fam) & (s.method == method) & (s.pos == pos) & s.seed.notna() & (s["rank"] <= 1024)]
    g = q.groupby("rank")[col]
    return g.mean().index.values, g.mean().values, g.min().values, g.max().values


def learned_points(s, col="dnll"):
    q = s[(s.family == "S4") & s.method.str.startswith("learned_")].copy()
    return q.sort_values("rank")


# ----------------------------------------------------------------------------------------------- Fig 1
def fig1():
    p = S1 / "eigenvalues.npz"
    ec = load(S1 / "energy_curves.csv")
    lg = load(S1 / "local_vs_global.csv")
    if not p.exists() or ec is None:
        SKIPPED.append("fig1 (stage1 missing)")
        return
    z = np.load(p)
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.1))
    ax = axs[0]
    cols = {"d1": C["PCA"], "d2": C["Functional"], "d3": C["Learned"], "h2": C["Static"]}
    names = {"d1": "update δ₁ (b1)", "d2": "update δ₂ (b2)", "d3": "update δ₃ (b3, terminal)", "h2": "state h₂"}
    for o, c in cols.items():
        ev = np.sort(z[f"wt_calib|{o}|u"])[::-1]
        ev = np.clip(ev, 1e-12, None) / ev.sum()
        ax.plot(np.arange(1, len(ev) + 1), ev, color=c, lw=1.4, label=names[o], ls="--" if o == "h2" else "-")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("eigen-direction index i")
    ax.set_ylabel("λᵢ / Σλ (uncentered second moment)")
    ax.set_title("(a) eigenvalue spectrum, WikiText calib", loc="left", fontsize=8.5)
    ax.legend(fontsize=7)
    ax = axs[1]
    for o, c in list(cols.items())[:3]:
        for ev_set, ls in (("wt_calib", "-"), ("wt_dev", "--"), ("c4_dev", ":")):
            q = ec[(ec.basis_set == "wt_calib") & (ec.eval_set == ev_set) & (ec.obj == o) & (~ec.centered)]
            if len(q):
                ax.plot(q.r, q.energy, color=c, ls=ls, lw=1.3)
    ax.plot([], [], color=INK2, ls="-", label="fit set (wt_calib)")
    ax.plot([], [], color=INK2, ls="--", label="held-out wt_dev")
    ax.plot([], [], color=INK2, ls=":", label="held-out C4 dev")
    rank_axis(ax, (1, 8, 64, 512, 2048))
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("rank r of global basis")
    ax.set_ylabel("fraction of update energy captured")
    ax.set_title("(b) global PCA energy (colours as in a)", loc="left", fontsize=8.5)
    ax.legend(fontsize=7, loc="upper left")
    ax = axs[2]
    if lg is not None:
        lg = lg.set_index(lg.columns[0])
        rs = [8, 16, 32, 64, 128, 256]
        for o, c in list(cols.items())[:3]:
            if o in lg.index:
                ax.plot(rs, [lg.loc[o, f"local_energy_r{r}"] for r in rs], color=c, marker="o", label=f"{o}: per-sequence SVD")
                ax.plot(rs, [lg.loc[o, f"global_energy_r{r}"] for r in rs], color=c, marker="o", mfc="white", ls="--",
                        label=f"{o}: global basis")
        rank_axis(ax, rs)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("rank r")
        ax.set_ylabel("energy captured (wt_dev, 511-token sequences)")
        ax.set_title("(c) within-sequence vs shared low rank", loc="left", fontsize=8.5)
        ax.legend(fontsize=6.5, ncol=1)
    fig.tight_layout()
    save(fig, "fig1_update_spectrum")


# ----------------------------------------------------------------------------------------------- Fig 2
def fig2(s):
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.3))
    ax = axs[0]
    fam = {"dpca": ("PCA", "Δ-PCA (loop-specific)"), "hpca": ("Other", "state PCA"), "rand": ("Random", "random"),
           "ng_clean": ("Functional", "norm. clean grad"), "bottom": ("Static", "bottom PCA (neg. control)")}
    for m, (k, lab) in fam.items():
        q = s[(s.family == "S2") & (s.method == m) & (s.pos == "b1") & ((s.seed == 0) | s.seed.isna())].dropna(subset=["upd_energy_kept_b1"])
        if len(q):
            ax.plot(q.upd_energy_kept_b1, q.dnll, marker=M.get(k, "o"), color=C[k], ls="none", label=lab, mec="white", mew=0.6)
    z = s[(s.cfg == "S2|zero|b1|r0")]
    if len(z):
        ax.axhline(float(z.dnll.iloc[0]), color=C["Static"], ls=":", lw=1)
        ax.text(0.30, float(z.dnll.iloc[0]) - 0.004, "zero update at b1 (= 3-loop readout)", ha="left", va="top", fontsize=6.5,
                color=INK2, transform=ax.get_yaxis_transform())
    ax.set_xlabel("fraction of δ₁ energy kept (per token, wt_dev)")
    ax.set_ylabel("ΔNLL vs full (nats/token)")
    ax.set_title("(a) Stage 2, single boundary b1, ranks 8–1024", loc="left", fontsize=8.5)
    ax.legend(fontsize=6.5)
    ax = axs[1]
    fam4 = {"bn_cpca": ("PCA", "cumulative-state PCA"), "bn_rand": ("Random", "random (seed 0)"),
            "bn_nfisher": ("Functional", "norm. Fisher"), "learned": ("Learned", "learned (KL)")}
    for m, (k, lab) in fam4.items():
        if m == "learned":
            q = s[(s.family == "S4") & s.method.str.startswith("learned_")]
        else:
            q = s[(s.family == "S4") & (s.method == m) & ((s.seed == 0) | s.seed.isna())]
        q = q.dropna(subset=["dyn_energy_kept_b1"])
        if len(q):
            ax.plot(q.dyn_energy_kept_b1, q.R, marker=M[k], color=C[k], ls="none", label=lab, mec="white", mew=0.6)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axhline(1, color=INK2, lw=0.8, ls=":")
    ax.set_ylim(-1.0, 1.05)
    ax.set_xlabel("fraction of dynamic-state energy ‖h₂−h₁‖² kept")
    ax.set_ylabel("recurrent benefit retained R")
    ax.set_title("(b) Stage 4 bottleneck (b1,b2), ranks 8–1024", loc="left", fontsize=8.5)
    ax.legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    save(fig, "fig2_energy_vs_function")


# ----------------------------------------------------------------------------------------------- Fig 3 / 6
def curves(ax, s, col, func="bn_nfisher", show_rand=True, logy=False):
    if show_rand:
        r, mu, lo, hi = rand_band(s, col)
        if len(r):
            ax.fill_between(r, lo, hi, color=C["Random"], alpha=0.18, lw=0)
            ax.plot(r, mu, color=C["Random"], marker=M["Random"], label="Random (mean, seed range)")
    for m, k, lab in (("bn_cpca", "PCA", "PCA (cumulative state)"), (func, "Functional", f"Functional ({func[3:]})")):
        r, y, lo, hi = series(s, m, col)
        if len(r):
            ax.fill_between(r, lo, hi, color=C[k], alpha=0.18, lw=0)
            ax.plot(r, y, color=C[k], marker=M[k], label=lab)
    q = learned_points(s, col)
    if len(q):
        for i, (_, row) in enumerate(q.iterrows()):
            ext = row.method.endswith("_x")
            ax.errorbar(row["rank"] * (1.06 if "rand" in row.method else 1.0), row[col],
                        yerr=[[row[col] - row[col + "_lo"]], [row[col + "_hi"] - row[col]]], color=C["Learned"],
                        marker=M["Learned"], mfc="white" if "rand" in row.method else (C["Learned"] if not ext else "#c9bff5"),
                        ls="none", capsize=2, label=None)
        ax.plot([], [], color=C["Learned"], marker="D", ls="none", label="Learned, PCA init (filled: P0, light: extended)")
        if q.method.str.contains("rand").any():
            ax.plot([], [], color=C["Learned"], marker="D", mfc="white", ls="none", label="Learned, random init")
    rank_axis(ax, (8, 16, 32, 64, 128, 256, 512, 1024))
    if logy:
        ax.set_yscale("log")


def fig3(sets):
    fig, axs = plt.subplots(1, len(sets), figsize=(4.4 * len(sets), 3.4), squeeze=False)
    for ax, (title, s) in zip(axs[0], sets):
        curves(ax, s, "dnll")
        st = s[s.cfg.isin(["S4|static|b12|r0", "BASE|static"])]
        if len(st):
            ax.axhline(float(st.dnll.iloc[0]), color=C["Static"], ls="--", lw=1)
            ax.text(1024, float(st.dnll.iloc[0]), "static-only (r = 0) ", va="bottom", ha="right", fontsize=7, color=INK2)
        r3 = s[s.cfg == "BASE|readout3"]
        if len(r3):
            ax.axhline(float(r3.dnll.iloc[0]), color=C["Readout3"], ls=":", lw=1)
            ax.text(8, float(r3.dnll.iloc[0]), " 3 loops, full state", va="bottom", ha="left", fontsize=7, color=INK2)
        ax.axhline(0, color=C["Full"], lw=0.9)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("dynamic state dimension r (static anchor h₁ is d = 2048)")
        ax.set_ylabel("ΔNLL vs full 4-loop model (nats/token)")
        ax.set_title(title, loc="left", fontsize=8.5)
    axs[0][0].legend(fontsize=6.5, loc="upper right")
    fig.tight_layout()
    save(fig, "fig3_rank_performance")


def fig6(sets):
    fig, axs = plt.subplots(1, len(sets), figsize=(4.4 * len(sets), 3.4), squeeze=False)
    for ax, (title, s) in zip(axs[0], sets):
        curves(ax, s, "R")
        for y, lab in ((0.9, "0.90 (Strong Go)"), (0.8, "0.80 (Go)")):
            ax.axhline(y, color=INK2, ls=":", lw=0.9)
            ax.text(1100, y, lab, fontsize=6.5, color=INK2, va="bottom", ha="right")
        r3 = s[s.cfg == "BASE|readout3"]
        if len(r3):
            ax.axhline(float(r3.R.iloc[0]), color=C["Readout3"], ls="--", lw=0.9)
            ax.text(8, float(r3.R.iloc[0]), " 3 loops, full state", fontsize=6.5, color=INK2, va="bottom")
        ax.axhline(0, color=C["Static"], lw=0.9)
        ax.set_ylim(-1.0, 1.05)
        ax.set_xlabel("dynamic state dimension r")
        ax.set_ylabel("R = (NLL_static − NLL_comp)/(NLL_static − NLL_full)")
        D = s[s.cfg == "BASE|full"]
        if len(D):
            ax.set_title(f"{title}  (D = {float(D.D.iloc[0]):.3f} [{float(D.D_lo.iloc[0]):.3f}, {float(D.D_hi.iloc[0]):.3f}])",
                         loc="left", fontsize=8)
    axs[0][0].legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    save(fig, "fig6_benefit_retained")


# ----------------------------------------------------------------------------------------------- Fig 4
def fig4(s):
    fig, axs = plt.subplots(1, 2, figsize=(8.8, 3.4))
    ax = axs[0]
    pcol = {"b1": C["PCA"], "b2": C["Functional"], "b12": C["Learned"], "b123": C["Random"]}
    plab = {"b1": "b1 only", "b2": "b2 only", "b12": "b1+b2 (closed loop)", "b123": "b1+b2+b3"}
    sums = {}
    for pos in ("b1", "b2", "b12", "b123"):
        r, y, lo, hi = series(s, "dpca", "dnll", fam="S2", pos=pos)
        if len(r):
            ax.fill_between(r, lo, hi, color=pcol[pos], alpha=0.15, lw=0)
            ax.plot(r, y, color=pcol[pos], marker="o", label=plab[pos])
            sums[pos] = dict(zip(r, y))
    if "b1" in sums and "b2" in sums:
        rr = sorted(set(sums["b1"]) & set(sums["b2"]))
        ax.plot(rr, [sums["b1"][r] + sums["b2"][r] for r in rr], color=INK2, ls="--", lw=1.1, label="additive prediction b1 + b2")
    z = s[s.cfg.isin(["S2|zero|b12|r0"])]
    if len(z):
        ax.axhline(float(z.dnll.iloc[0]), color=C["Static"], ls=":", lw=1)
        ax.text(9, float(z.dnll.iloc[0]), " zero b1+b2 (static)", ha="left", va="bottom", fontsize=6.5, color=INK2)
    rank_axis(ax, (8, 32, 128, 512, 1024))
    ax.set_yscale("log")
    ax.set_xlabel("rank r (loop-specific Δ-PCA)")
    ax.set_ylabel("ΔNLL vs full (nats/token, log)")
    ax.set_title("(a) single vs consecutive update projection", loc="left", fontsize=8.5)
    ax.legend(fontsize=6.5, loc="lower left")
    ax = axs[1]
    for pos, ls in (("b12", "-"), ("b123", "--")):
        q = s[(s.family == "S2") & (s.method == "dpca") & (s.pos == pos) & (s["rank"] <= 1024)].sort_values("rank")
        # h2, h3 are identical under b1+b2 and b1+b2+b3 (b3 only changes h4), so b1+b2+b3 shows h4 only
        for t, c in ((2, C["PCA"]), (3, C["Functional"]), (4, C["Learned"])):
            if f"state_err_h{t}" in q and (pos == "b12" or t == 4):
                ax.plot(q["rank"], q[f"state_err_h{t}"], color=c, ls=ls, marker="o" if ls == "-" else None,
                        label=f"h{t}, {plab[pos]}")
    rank_axis(ax, (8, 32, 128, 512, 1024))
    ax.set_yscale("log")
    ax.set_xlabel("rank r")
    ax.set_ylabel("relative state error ‖h′ₜ − hₜ‖/‖hₜ‖ (token mean)")
    ax.set_title("(b) error carried across loops", loc="left", fontsize=8.5)
    ax.legend(fontsize=6.2, loc="lower left", title="h2, h3 coincide for b1+b2+b3", title_fontsize=6)
    fig.tight_layout()
    save(fig, "fig4_single_vs_consecutive")


# ----------------------------------------------------------------------------------------------- Fig 5
def fig5(sets, r=128):
    fig, axs = plt.subplots(1, len(sets), figsize=(4.8 * len(sets), 3.9), squeeze=False)
    for ax, (title, s) in zip(axs[0], sets):
        rows = [("BASE|full", "Full recurrence (4 loops)", C["Full"]), ("BASE|readout3", "3 loops, full state (reference)", C["Readout3"]),
                ("S4|static|b12|r0", "S1 static only (r = 0)", C["Static"]), ("BASE|static", "S1 static only (r = 0)", C["Static"]),
                (f"S4|bn_rand|b12|r{r}|s0", "S2 random (seed 0)", C["Random"]),
                (f"S4|bn_cpca|b12|r{r}", "S3a cumulative-state PCA", C["PCA"]), (f"S4|bn_dpca|b12|r{r}", "S3b update PCA", C["PCA"]),
                (f"S4|bn_cpca_ls|b12|r{r}", "S3c loop-specific PCA", C["PCA"]),
                (f"S4|bn_nfisher|b12|r{r}", "S4 norm. Fisher basis", C["Functional"]),
                (f"S4|bn_ngclean|b12|r{r}", "S4 norm. clean-grad basis", C["Functional"])]
        for m in sorted(s[(s.family == "S4") & s.method.str.startswith("learned_") & (s["rank"] == r)].method):
            rows.append((f"S4|{m}|b12|r{r}", f"S5 {m.replace('learned_', 'learned ')}", C["Learned"]))
        rows += [(f"S4|noanchor|b12|r{r}", "S6 no static anchor", C["Other"]), (f"S4|meananchor|b12|r{r}", "S7 mean anchor", C["Other"]),
                 (f"S4|shuffle|b12|r{r}", "S9 shuffled z (b kept)", C["Other"])]
        seen, ys = set(), []
        for cfg, lab, col in rows:
            q = s[s.cfg == cfg]
            if not len(q) or lab in seen:
                continue
            seen.add(lab)
            ys.append((lab, float(q.nll_comp.iloc[0]), float(q.nll_comp_lo.iloc[0]), float(q.nll_comp_hi.iloc[0]), col))
        y = np.arange(len(ys))[::-1]
        stat = s[s.cfg.isin(["S4|static|b12|r0", "BASE|static"])].nll_comp
        xmax = (float(stat.iloc[0]) + 0.35) if len(stat) else 3.0
        for yi, (lab, v, lo, hi, col) in zip(y, ys):
            if v > xmax:
                ax.plot(xmax - 0.01, yi, marker=">", color=col, ms=6)
                ax.text(xmax - 0.03, yi + 0.18, f"off scale: {v:.2f} [{lo:.2f}, {hi:.2f}]", fontsize=6, color=INK2, ha="right")
                continue
            ax.errorbar(v, yi, xerr=[[v - lo], [hi - v]], color=col, marker="o", capsize=2, ls="none")
            ax.text(v + 0.01, yi + 0.2, f"{v:.3f}", fontsize=6, color=INK2)
        ax.set_yticks(y)
        ax.set_yticklabels([t[0] for t in ys], fontsize=7)
        full = s[s.cfg == "BASE|full"].nll_comp
        if len(full):
            ax.axvline(float(full.iloc[0]), color=C["Full"], lw=0.8, ls=":")
        if len(stat):
            ax.axvline(float(stat.iloc[0]), color=C["Static"], lw=0.8, ls=":")
        ax.set_xlabel(f"NLL (nats/token), dynamic state r = {r}; 95% doc-bootstrap CI")
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.set_xlim(right=xmax)
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig5_bottleneck_vs_static")


# ----------------------------------------------------------------------------------------------- Fig 7
def fig7(dev, c4):
    ov = load(S1 / "subspace_overlap.csv")
    tr = load(S1 / "cross_loop_transfer.csv")
    if ov is None or tr is None:
        SKIPPED.append("fig7 (stage1 missing)")
        return
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3))
    ax = axs[0]
    objs = ["d1", "d2", "d3"]
    q = tr[(tr.family == "updates") & (tr.r == 128)]
    mat = np.full((3, 3), np.nan)
    for i, a in enumerate(objs):
        for j, b in enumerate(objs):
            v = q[(q.basis_obj == a) & (q.eval_obj == b)]
            if len(v):
                mat[i, j] = float(v.energy.iloc[0])
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=max(0.6, np.nanmax(mat)))
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if mat[i, j] > 0.4 else INK)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"eval {o}" for o in objs])
    ax.set_yticks(range(3))
    ax.set_yticklabels([f"basis {o}" for o in objs])
    ax.grid(False)
    ax.set_title("(a) cross-loop energy at r = 128 (wt_calib)", loc="left", fontsize=8.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="energy captured")
    ax = axs[1]
    for (a, b), c in ((("d1", "d2"), C["PCA"]), (("d2", "d3"), C["Functional"]), (("d1", "d3"), C["Learned"])):
        v = ov[(ov.a == a) & (ov.b == b)].sort_values("r")
        if len(v):
            ax.plot(v.r, v.overlap, color=c, marker="o", label=f"{a} vs {b}")
            ax.plot(v.r, v.random_expect, color=c, ls=":", lw=0.9)
    ax.plot([], [], color=INK2, ls=":", label="random-subspace expectation r/d")
    rank_axis(ax, (8, 32, 128, 512))
    ax.set_ylim(0, 1)
    ax.set_xlabel("rank r")
    ax.set_ylabel("subspace overlap ‖UₐᵀU_b‖²_F / r")
    ax.set_title("(b) shared directions across loops", loc="left", fontsize=8.5)
    ax.legend(fontsize=6.5, loc="lower right")
    ax = axs[2]
    if dev is not None and c4 is not None:
        for m, k in (("bn_cpca", "PCA"), ("bn_nfisher", "Functional")):
            for s, ls, lab in ((dev, "-", "WikiText dev"), (c4, "--", "C4 dev")):
                r, y, lo, hi = series(s, m, "R")
                if len(r):
                    ax.plot(r, y, color=C[k], ls=ls, marker=M[k], mfc="white" if ls == "--" else C[k], label=f"{k}, {lab}")
        r, mu, lo, hi = rand_band(dev, "R")
        ax.plot(r, mu, color=C["Random"], marker=M["Random"], label="Random, WikiText dev")
        rank_axis(ax, (8, 32, 128, 512, 1024))
        ax.set_ylim(-1, 1)
        ax.set_xlabel("dynamic state dimension r (bases fit on WikiText calib)")
        ax.set_ylabel("recurrent benefit retained R")
        ax.set_title("(c) cross-corpus transfer of bottleneck bases", loc="left", fontsize=8.5)
        ax.legend(fontsize=6.3, loc="lower right")
    else:
        SKIPPED.append("fig7c (c4 sweep missing)")
    fig.tight_layout()
    save(fig, "fig7_transfer")


# ----------------------------------------------------------------------------------------------- Fig 8
def fig8():
    p = CONF / "mc_summary.csv"
    if not p.exists():
        SKIPPED.append("fig8 (downstream confirmation NOT RUN)")
        return
    mc = pd.read_csv(p)
    mc = mc[mc.metric == "acc_norm"]
    tasks = list(mc.task.unique())
    fig, axs = plt.subplots(1, len(tasks), figsize=(3.6 * len(tasks), 3.2), squeeze=False)
    for ax, t in zip(axs[0], tasks):
        q = mc[mc.task == t]
        full = q[q.policy == "BASE|full"]
        stat = q[q.policy == "BASE|static"]
        for fam, pref, k in (("PCA", "S4|bn_cpca|", "PCA"), ("Functional", "S4|bn_n", "Functional"), ("Learned", "S4|learned_", "Learned"),
                             ("Random", "S4|bn_rand|", "Random")):
            g = q[q.policy.str.startswith(pref)].copy()
            if not len(g):
                continue
            g["rank"] = g.policy.str.extract(r"\|r(\d+)")[0].astype(int)
            g = g.sort_values("rank")
            ax.errorbar(g["rank"], g.acc, yerr=[g.drop_hi - g.drop_pp, g.drop_pp - g.drop_lo], color=C[k], marker=M[k],
                        capsize=2, label=fam, ls="-" if fam != "Learned" else "none")
        if len(full):
            ax.axhline(float(full.acc.iloc[0]), color=C["Full"], lw=0.9)
            ax.text(1.0, float(full.acc.iloc[0]), "full ", ha="right", va="bottom", fontsize=6.5, color=INK2, transform=ax.get_yaxis_transform())
        if len(stat):
            ax.axhline(float(stat.acc.iloc[0]), color=C["Static"], ls="--", lw=0.9)
            ax.text(1.0, float(stat.acc.iloc[0]), "static-only ", ha="right", va="top", fontsize=6.5, color=INK2, transform=ax.get_yaxis_transform())
        rank_axis(ax, (32, 64, 128, 256, 512))
        n = int(q.n.iloc[0])
        fs = full_static = q[q.policy == "BASE|static"]
        rel = "" if not len(fs) else (" (full−static CI excludes 0)" if bool(fs.benefit_reliable.iloc[0]) else " (no reliable recurrent benefit)")
        ax.set_title(f"{t}, n = {n}{rel}", loc="left", fontsize=7.5)
        ax.set_xlabel("dynamic state dimension r")
        ax.set_ylabel("acc_norm (%); bars: paired 95% CI of drop")
    axs[0][0].legend(fontsize=6.5)
    fig.tight_layout()
    save(fig, "fig8_downstream")


# ----------------------------------------------------------------------------------------------- Fig S1 (Stage 6)
def figS1():
    S6 = RES / "stage6"
    sets = [("Ouro-1.4B (d = 2048), WikiText confirm", CONF / "lm_wt_confirm" / "summary.csv", 2048),
            ("Ouro-2.6B (d = 2048), WikiText confirm", S6 / "ouro26" / "sweep_wt_confirm" / "summary.csv", 2048),
            ("Qwen2.5-1.5B dense, 4×7-layer blocks (d = 1536)", S6 / "qwen" / "sweep_qwen_wt_confirm" / "summary.csv", 1536)]
    sets = [(t, pd.read_csv(p), d) for t, p, d in sets if Path(p).exists()]
    if len(sets) < 2:
        SKIPPED.append("figS1 (stage 6 missing)")
        return
    fig, axs = plt.subplots(1, len(sets), figsize=(4.3 * len(sets), 3.4), squeeze=False)
    for ax, (title, s, d) in zip(axs[0], sets):
        q = s[(s.family == "S4") & (s.method == "bn_rand") & ((s.seed == 0) | s.seed.isna()) & (s["rank"] < d)].sort_values("rank")
        ax.plot(q["rank"] / d, q.R, color=C["Random"], marker=M["Random"], label="Random (seed 0)")
        for m, k, lab in (("bn_cpca", "PCA", "PCA (cumulative state)"), ("bn_nfisher", "Functional", "Functional (norm. Fisher)")):
            q = s[(s.family == "S4") & (s.method == m) & (s["rank"] < d)].sort_values("rank")
            if len(q):
                ax.fill_between(q["rank"] / d, q.R_lo, q.R_hi, color=C[k], alpha=0.18, lw=0)
                ax.plot(q["rank"] / d, q.R, color=C[k], marker=M[k], label=lab)
        q = s[(s.family == "S4") & s.method.str.contains("learned_")]
        if len(q):
            ax.errorbar(q["rank"] / d, q.R, yerr=[q.R - q.R_lo, q.R_hi - q.R], color=C["Learned"], marker="D", ls="none",
                        capsize=2, label="Learned (KL)")
        r3 = s[s.cfg == "BASE|readout3"]
        if len(r3) and "Ouro" in title:
            ax.axhline(float(r3.R.iloc[0]), color=C["Readout3"], ls="--", lw=0.9)
            ax.text(0.5, float(r3.R.iloc[0]) + 0.01, "3 loops, full state ", fontsize=6.5, color=INK2, va="bottom", ha="right")
        ax.axhline(0, color=C["Static"], lw=0.9)
        ax.set_xscale("log", base=2)
        ax.set_ylim(-1.0, 1.05)
        ax.set_xlabel("relative dynamic dimension r / d")
        ax.set_ylabel("R (retained fraction of the static→full gap)")
        D = s[s.cfg == "BASE|full"]
        ax.set_title(f"{title}\nD = {float(D.D.iloc[0]):.3f} nats" + (" (skip blocks 2–3)" if "dense" in title else ""),
                     loc="left", fontsize=7.5)
    axs[0][0].legend(fontsize=6.5, loc="lower left")
    fig.tight_layout()
    save(fig, "figS1_stage6_models")


def main():
    dev = load(EXP / "sweep_wt_dev" / "summary.csv")
    c4 = load(EXP / "sweep_c4_dev" / "summary.csv")
    cw = load(CONF / "lm_wt_confirm" / "summary.csv")
    cc = load(CONF / "lm_c4_confirm" / "summary.csv")
    fig1()
    if dev is not None:
        fig2(dev)
        fig4(cw if cw is not None else dev)
    sets = [(t, s) for t, s in (("WikiText dev (exploratory)", dev), ("WikiText confirm C (frozen)", cw), ("C4 confirm (frozen)", cc)) if s is not None]
    if sets:
        fig3(sets)
        fig6(sets)
        fig5([x for x in sets if "confirm" in x[0]] or sets[:1])
    fig7(dev, c4)
    fig8()
    figS1()
    (FIG / "figures_manifest.json").write_text(json.dumps({"made": MADE, "skipped": SKIPPED}, indent=1))
    print("made", MADE)
    print("skipped", SKIPPED)


if __name__ == "__main__":
    main()
