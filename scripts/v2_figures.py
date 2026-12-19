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
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.3), gridspec_kw={"width_ratios": [2.1, 1]})
    show = [("G2", "random projection  x + Pδ", S[0]), ("G4", "orthogonal part only  x + ε", S[7]),
            ("G5", "aδ + random ⊥ noise, ‖·‖ = ‖ε‖", S[2]), ("G3", "parallel part only  x + aδ", S[3]),
            ("G7", "energy-matched parallel  x + √a δ", S[6])]
    for c, lab, col in show:
        q = t[t.cond == c].sort_values("rank")
        ax.plot(q["rank"], q.dnll, "-o", color=col, label=lab, ms=3.5)
        ax.fill_between(q["rank"], q.lo, q.hi, color=col, alpha=0.15, lw=0)
    E = st["E"]
    ax.plot(E["ranks"], E["pred"], "--", color=INK2, lw=1.2, label=f"grid prediction of G2 (held-out R² {E['explained_fraction_heldout']:.2f})")
    ax.axvline(1024, color=INK2, lw=0.8, ls=":")
    ax.text(1040, 0.07, "d/2", color=INK2, fontsize=7.5)
    ax.axhline(st["G1"]["diff"], color=INK2, lw=0.8)
    ax.text(1080, st["G1"]["diff"] + 0.02, "skip loop-2 update (= 3 loops)", color=INK2, fontsize=7)
    ax.set_xlabel("rank r of the Haar projection at b1 (d = 2048)")
    ax.set_ylabel("ΔNLL vs full 4 loops (nats/token, dev2)")
    ax.set_xlim(0, 2048)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    ax.set_title(f"a  random-projection damage follows its orthogonal error (worst r = {st['worst']['point_rank']})",
                 loc="left", fontsize=9)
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
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    im = ax.imshow(np.clip(Z, 1e-4, None), origin="lower", cmap="Blues", norm=PowerNorm(0.35, vmin=0, vmax=Z.max()),
                   extent=(-0.125, 1.125, -0.5, len(B) - 0.5), aspect="auto")
    for i, b in enumerate(B):
        for j, a in enumerate(A):
            v = Z[i, j]
            ax.text(a, i + 0.3, f"{v:.3f}" if abs(v) < 1 else f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.6 else INK)
    ax.set_xticks(A)
    ax.set_yticks(range(len(B)))
    ax.set_yticklabels([str(b) for b in B])
    ax.set_xlabel("α (parallel coefficient: x + αδ)")
    ax.set_ylabel("β (orthogonal noise: + β‖δ‖ĝ, ĝ ⊥ δ)")
    # Haar projection coordinates (a, sqrt(eps_rel2)) mapped onto the β row index by interpolation
    co = np.array(st["E"]["coords_a_beta"])
    yi = np.interp(co[:, 1], B, range(len(B)))
    ax.plot(co[:, 0], yi, "-o", color=S[7], ms=3.5, lw=1.2, label="Haar G2 coordinates (r = 32 … 2016)")
    for (x, y), r in zip(zip(co[:, 0], yi), st["E"]["ranks"]):
        if r in (128, 512, 1024, 1536):
            ax.annotate(str(r), (x, y), xytext=(0, -10), textcoords="offset points", fontsize=6.5, color=INK, ha="center")
    ax.grid(False)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False)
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
    ax2.legend(fontsize=7, loc="upper left")
    ax2.set_title("b  non-additivity of compressing b1 and b2", loc="left", fontsize=9)
    fig.tight_layout()
    save(fig, "fig3_depth_nonadditivity")


# ----------------------------------------------------------------------------------------------------- Figure 4
def fig4():
    tr = RES2 / "explore" / "train"
    runs = {"T0 wt_calib_big 1000 (v1 LR)": "M1-r128-T0-s0", "T1 wt_calib_big 4000 (v1 LR)": "M1-r128-T1-s0",
            "T2 train2 1000 (v1 LR)": "M1-r128-T2-s0-v1lr", "T3 train2 4000 (v1 LR)": "M1-r128-T3-s0-v1lr",
            "T2 train2 1000 (LR 3e-3)": "M1-r128-T2-s0", "T3 train2 4000 (LR 3e-3)": "M1-r128-T3-s0"}
    cols = [S[0], S[1], S[2], S[6], S[3], S[7]]
    have = {k: jload(tr / f"{v}.json") for k, v in runs.items()}
    if not any(have.values()):
        SKIPPED.append("fig4")
        return
    arms = pd.read_csv(AN / "arms.csv") if (AN / "arms.csv").exists() else None
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.5))
    for (lab, d), c in zip(have.items(), cols):
        if not d:
            continue
        cur = [x for x in d["curve"] if x.get("es_kl") is not None]
        st = [x["step"] for x in cur]
        axs[0].plot(st, [x["es_kl"] for x in cur], "-", color=c, label=lab, lw=1.3)
        axs[0].plot(d["best_kl_step"], d["best_kl"], "o", color=c, ms=4)
        gp = [(x["step"], x["gap"]) for x in cur if x.get("gap") is not None]
        if gp:
            axs[1].plot(*zip(*gp), "-", color=c, lw=1.2)
    axs[0].set_xscale("log")
    axs[0].set_xlabel("optimizer steps (bs 8 × 512 tokens)")
    axs[0].set_ylabel("es2 KL(p_full ‖ p_bn)")
    axs[0].set_ylim(0.055, 0.105)
    axs[0].legend(fontsize=6.5)
    axs[0].set_title("a  M1 r128: held-out KL (dot = selected checkpoint)", loc="left", fontsize=9)
    axs[1].axhline(0, color=INK2, lw=0.8)
    axs[1].set_xscale("log")
    axs[1].set_xlabel("optimizer steps")
    axs[1].set_ylabel("es2 KL − train KL (overfitting gap)")
    axs[1].set_title("b  2,048 documents overfit; 24,576 do not", loc="left", fontsize=9)
    if arms is not None:
        q = arms[(arms.family == "M1") & (arms.r == 128)].copy()
        q["lab"] = q.budget + np.where(q.tag.fillna("") == "v1lr", " v1 LR", " LR 3e-3")
        q = q.sort_values("dnll", ascending=False)
        y = np.arange(len(q))
        axs[2].errorbar(q.dnll, y, xerr=[q.dnll - q.dnll_lo, q.dnll_hi - q.dnll], fmt="o", color=S[6], capsize=2)
        axs[2].set_yticks(y)
        axs[2].set_yticklabels([f"{l} (n={n})" for l, n in zip(q.lab, q.n_seeds)])
        axs[2].set_xlabel("dev2 ΔNLL vs full (nats/token)")
        axs[2].set_title("c  M1 r128 arms on dev2", loc="left", fontsize=9)
    fig.tight_layout()
    save(fig, "fig4_training_scaling")


def _arms_table():
    for src, p in (("confirm2", CONF / "arms_confirm2.csv"), ("dev2", AN / "arms.csv")):
        if p.exists():
            t = pd.read_csv(p)
            if "family" not in t:
                t["family"] = t.arm.str.split("-").str[0]
                t["r"] = t.arm.str.extract(r"-r(\d+)-")[0].astype(int)
                t["budget"] = t.arm.str.extract(r"-(T\d)")[0]
                t["tag"] = t.arm.str.extract(r"-T\d-?(.*)$")[0].fillna("")
            return src, t
    return None, None


# ----------------------------------------------------------------------------------------------------- Figure 5
def fig5():
    st = jload(AN / "stage11.json")
    src, t = _arms_table()
    if st is None or t is None:
        SKIPPED.append("fig5")
        return
    fams = ["M2g", "M2d", "M3a", "M3"]
    lab = {"M1": "M1 orthogonal (tied)", "M2g": "M2g + global scale", "M2d": "M2d + per-direction scale",
           "M3a": "M3a untied orthonormal", "M3": "M3 untied general low-rank"}
    keys = [k for k in ("r32_T2", "r64_T2", "r128_T2", "r128_T3") if k in st]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.7), gridspec_kw={"width_ratios": [1.35, 1]})
    for k, f in enumerate(fams):
        xs, ys, lo, hi, ns = [], [], [], [], []
        for g, key in enumerate(keys):
            rec = st[key].get(f)
            if isinstance(rec, dict) and rec.get("rel_reduction") is not None:
                xs.append(g + (k - 1.5) * 0.15)
                ys.append(100 * rec["rel_reduction"])
                lo.append(100 * rec["lo"])
                hi.append(100 * rec["hi"])
                ns.append(rec["n_seeds"])
        if xs:
            ys, lo, hi = map(np.array, (ys, lo, hi))
            ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt="o", color=FAM[f], capsize=2, ms=4, label=lab[f])
            for x, y, n in zip(xs, hi, ns):
                ax.annotate(f"n={n}", (x, y), xytext=(0, 3), textcoords="offset points", fontsize=5.5, color=INK2,
                            ha="center")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axhline(20, color=INK2, lw=0.8, ls="--")
    ax.text(-0.4, 18.8, "decision B threshold (20%)", fontsize=6.5, color=INK2, ha="left")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([k.replace("_", "\n").replace("T2", "1000 steps").replace("T3", "4000 steps") for k in keys])
    ax.set_ylabel("reduction of M1's residual ΔNLL (%)")
    ax.legend(fontsize=6.5, loc="center left")
    ax.set_title("a  paired gain over M1 (same rank, same budget; dev2)", loc="left", fontsize=9)
    q = t[(t.budget == "T2") & (t.tag.fillna("") == "") & t.family.isin(["M1"] + fams)]
    for f in ["M1"] + fams:
        z = q[q.family == f].sort_values("r")
        if len(z):
            ax2.plot(z.r, z.dnll, "-o", color=FAM[f], ms=3.5, label=lab[f].split(" ")[0])
    ax2.set_xscale("log", base=2)
    ax2.set_xticks([32, 64, 128])
    ax2.set_xticklabels(["32", "64", "128"])
    ax2.set_xlabel("recurrent dimension r")
    ax2.set_ylabel(f"ΔNLL vs full 4 loops ({src})")
    ax2.legend(fontsize=6.5)
    ax2.set_title("b  absolute ΔNLL (seed mean, 1000 steps)", loc="left", fontsize=9)
    fig.tight_layout()
    save(fig, "fig5_orthogonal_scaled_untied")


# ----------------------------------------------------------------------------------------------------- Figure 6
def fig6():
    src, t = _arms_table()
    if t is None:
        SKIPPED.append("fig6")
        return
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    lm = None
    if src == "confirm2" and (CONF / "lm_confirm2.csv").exists():
        lm = pd.read_csv(CONF / "lm_confirm2.csv").set_index("policy")
    elif jload(AN / "stage10.json"):          # dev2: references from the Stage 10 analysis
        st = jload(AN / "stage10.json")
        ref = {k.replace("BN|pca|b12|r", "PCA|r").replace("IF|v1_r", "V1|r").split("_cpca")[0]: v for k, v in st["refs"].items()}
        ref["BASE|full3"] = st["base"]["full3"]
        lm = pd.DataFrame(ref).T
    series = []
    if lm is not None:
        series += [("PCA (frozen)", S[0], [(r, lm.loc[f"PCA|r{r}"]) for r in (32, 64, 128) if f"PCA|r{r}" in lm.index]),
                   ("v1 learned", S[5], [(r, lm.loc[f"V1|r{r}"]) for r in (32, 64, 128) if f"V1|r{r}" in lm.index])]
    for f, lab in (("M1", "M1 (train2, LR 3e-3)"), ("M3", "M3 untied")):
        q = t[(t.family == f) & (t.budget == "T2") & (t.tag.fillna("") == "")].sort_values("r")
        series.append((lab, FAM[f], [(row.r, row) for row in q.itertuples()]))
    for lab, c, pts in series:
        if not pts:
            continue
        rs = [p[0] for p in pts]
        R = [p[1]["R"] if isinstance(p[1], pd.Series) else p[1].R for p in pts]
        lo = [p[1]["R_lo"] if isinstance(p[1], pd.Series) else p[1].R_lo for p in pts]
        hi = [p[1]["R_hi"] if isinstance(p[1], pd.Series) else p[1].R_hi for p in pts]
        ax.errorbar(rs, R, yerr=[np.subtract(R, lo), np.subtract(hi, R)], fmt="-o", color=c, label=lab, capsize=2)
    for arm, f, lab, dx in (("M1-r128-T3-v1lr", "M1", "M1, 4000 steps (T*)", -4), ("M3-r128-T3", "M3", "M3, 4000 steps", 4)):
        q = t[t.arm == arm]
        if len(q):
            row = q.iloc[0]
            ax.errorbar([128 + dx], [row.R], yerr=[[row.R - row.R_lo], [row.R_hi - row.R]], fmt="D", mfc="white", color=FAM[f],
                        capsize=2, ms=5, label=lab)
    if lm is not None and "BASE|full3" in lm.index:
        ax.axhline(lm.loc["BASE|full3", "R"], color=INK, lw=1, ls="--")
        ax.text(34, lm.loc["BASE|full3", "R"] + 0.01, "full 3 loops (no bottleneck)", fontsize=7, color=INK)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks([32, 64, 128])
    ax.set_xticklabels(["32", "64", "128"])
    ax.minorticks_off()
    ax.set_xlabel("recurrent dynamic dimension r (persistent state is d + r)")
    ax.set_ylabel(f"retention R ({src})")
    ax.legend(fontsize=7, loc="center right")
    ax.set_title("Retention of the loop benefit vs dynamic dimension", loc="left", fontsize=9)
    fig.tight_layout()
    save(fig, "fig6_performance_vs_dimension")


# ----------------------------------------------------------------------------------------------------- Figure 7
def fig7():
    src, t = _arms_table()
    runs = pd.read_csv(AN / "runs.csv") if (AN / "runs.csv").exists() else None
    if t is None or runs is None:
        SKIPPED.append("fig7")
        return
    npar = runs.groupby("arm").n_trainable.first()
    t = t[(t.budget == "T2") & (t.tag.fillna("") == "")].copy()
    t["n_trainable"] = t.arm.map(npar)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    mk = {32: "v", 64: "s", 128: "o"}
    for f in ("M1", "M2g", "M2d", "M3a", "M3"):
        q = t[(t.family == f)]
        for row in q.itertuples():
            ax.errorbar(row.n_trainable, row.dnll, yerr=[[row.dnll - row.dnll_lo], [row.dnll_hi - row.dnll]],
                        fmt=mk.get(row.r, "o"), color=FAM[f], capsize=2, ms=5)
        ax.plot([], [], "o", color=FAM[f], label=f)
    for row in t[t.family.isin(["M4", "M5", "M6", "M1const", "M1loop", "M1tok"])].itertuples():
        ax.plot(row.n_trainable, row.dnll, "o", mfc="white", color=INK, ms=5)
        ax.annotate(row.family, (row.n_trainable, row.dnll), xytext=(4, -3), textcoords="offset points", fontsize=6.5,
                    color=INK)
    ax.plot([], [], "o", mfc="white", color=INK, label="P1 variant (r128, 1 seed)")
    for r, m in mk.items():
        ax.plot([], [], m, color=INK2, label=f"r = {r}")
    ax.set_xscale("log")
    ax.set_xlabel("trainable parameters of the interface")
    ax.set_ylabel(f"ΔNLL vs full ({src})")
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("Performance vs trainable parameters (equal training budget)", loc="left", fontsize=9)
    fig.tight_layout()
    save(fig, "fig7_performance_vs_parameters")


# ----------------------------------------------------------------------------------------------------- Figure 8
def fig8():
    dec = jload(CONF / "decisions.json")
    if dec is None or not (CONF / "arms_cross2.csv").exists():
        SKIPPED.append("fig8")
        return
    a2 = pd.read_csv(CONF / "arms_confirm2.csv").set_index("arm")
    x2 = pd.read_csv(CONF / "arms_cross2.csv").set_index("arm")
    l2 = pd.read_csv(CONF / "lm_confirm2.csv").set_index("policy")
    lx = pd.read_csv(CONF / "lm_cross2.csv").set_index("policy")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8))
    pts = [(p, l2.loc[p, "R"], lx.loc[p, "R"], INK2) for p in ("BASE|full3", "V1|r128") if p in l2.index and p in lx.index]
    pts += [(a, a2.loc[a, "R"], x2.loc[a, "R"], FAM.get(a.split("-")[0], INK2)) for a in a2.index if a in x2.index]
    label = {"BASE|full3": "full 3 loops", "V1|r128": "v1 learned r128",
             "M1-r128-T3-v1lr": "M1 r128 T* (4000 steps)", "M3-r128-T3": "M3 r128 4000 steps"}
    off = {"BASE|full3": (-10, 6), "V1|r128": (6, -10), "M1-r128-T0-v1lr": (6, -12), "M1-r128-T3-v1lr": (6, -10),
           "M3-r128-T3": (-30, 8), "M1-r32-T2": (6, -4), "M1-r64-T2": (-40, 6)}
    for lab, rx, ry, c in pts:
        ax.plot(rx, ry, "o", color=c, ms=4.5, mec="white", mew=0.6)
        if lab in label:
            ax.annotate(label[lab], (rx, ry), xytext=off[lab], textcoords="offset points", fontsize=6.5, color=INK)
    for f in ("M1", "M2g", "M2d", "M3a", "M3"):
        ax.plot([], [], "o", color=FAM[f], ms=4.5, label=f)
    ax.plot([], [], "o", color=INK2, ms=4.5, label="reference / P1")
    ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(0.0, 0.93), ncol=2, frameon=False)
    lim = [0.74, 0.95]
    ax.plot(lim, lim, ":", color=INK2, lw=0.8)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    if "PCA|r128" in l2.index:
        ax.text(0.745, 0.94, f"off scale: PCA r128 ({l2.loc['PCA|r128', 'R']:.2f}, {lx.loc['PCA|r128', 'R']:.2f})",
                fontsize=6.5, color=INK2, va="top")
    ax.set_xlabel("R on confirm2 (WikiText, held out)")
    ax.set_ylabel("R on cross2 (C4)")
    ax.set_title("a  cross-corpus replication of retention", loc="left", fontsize=9)
    md = dec.get("mc_macro_drop", {})
    rows = [(k, v) for k, v in md.items() if v]
    rows.sort(key=lambda kv: kv[1]["drop_pp"])
    y = np.arange(len(rows))
    ax2.errorbar([v["drop_pp"] for _, v in rows], y, xerr=[[v["drop_pp"] - v["lo"] for _, v in rows],
                                                          [v["hi"] - v["drop_pp"] for _, v in rows]], fmt="o", color=S[0], capsize=2)
    ax2.set_yticks(y)
    ax2.set_yticklabels([k.replace("BASE|", "") for k, _ in rows], fontsize=7)
    ax2.axvline(0, color=INK2, lw=0.8)
    for x0, lab in ((1, "Strong Go ≤ 1 pp"), (2, "Go ≤ 2 pp")):
        ax2.axvline(x0, color=INK2, lw=0.6, ls="--")
        ax2.text(x0, len(rows) - 0.4, lab, fontsize=6.5, color=INK2, rotation=90, va="top")
    ax2.set_xlabel("macro-average acc_norm drop vs full (pp; mc2 HellaSwag/PIQA/ARC-E)")
    ax2.set_title("b  downstream", loc="left", fontsize=9)
    fig.tight_layout()
    save(fig, "fig8_cross_corpus_downstream")


def main():
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8):
        try:
            f()
        except Exception as e:  # a figure failure must not hide the others
            SKIPPED.append(f"{f.__name__} ERROR {type(e).__name__}: {e}")
    print("made", MADE)
    print("skipped", SKIPPED)


if __name__ == "__main__":
    main()
