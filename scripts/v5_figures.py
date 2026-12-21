"""Pilot v5 figures 2-11 (CPU). Fig 1 is scripts/v5_fig_arch.py. Every panel is drawn only from result files that exist
(nothing simulated, nothing extrapolated); a figure whose inputs are missing is skipped and reported. Exploratory
(100M, single seed) and confirmation results are labelled. PDF + PNG into figures/v5/.

    scripts/v5_figures.py [fig02 fig03 ...]
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "pilot_v5"
AN = RES / "analysis"
OUT = ROOT / "figures" / "v5"
OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C = {"A": INK, "S": "#f47230", "R": "#0d4f9e", "HA": "#7b4fc9", "HR": "#00a3a3", "HE": "#b54c14", "O": "#008a17",
     "Oa": "#7fc97f", "RM": "#ee7fac", "B": "#5a9de8", "A3": "#8c8c8c"}
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
                     "lines.linewidth": 2.0, "lines.markersize": 6})
SKIPPED = []


def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("wrote", name, flush=True)


def lj(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def need(name, *objs):
    if any(o is None for o in objs):
        SKIPPED.append(name)
        print("SKIP", name, "(inputs missing)", flush=True)
        return False
    return True


def fam(n):
    if n.startswith(("A4", "A3", "A2")):
        return "A3" if n.startswith(("A3", "A2")) else "A"
    if n.startswith("S"):
        return "S"
    if n.startswith("R") and not n.startswith("RM"):
        return "R"
    if n.startswith("RM"):
        return "RM"
    if n.startswith("HE"):
        return "HE"
    if n.startswith(("HA",)):
        return "HA"
    if n.startswith(("HR",)):
        return "HR"
    if n.startswith("O"):
        return "Oa" if n.endswith("a") else "O"
    if n.startswith("B"):
        return "B"
    return "A"


def pct(c):
    return 100 * c["rel_ppl"], 100 * c["rel_ppl_ci"][0], 100 * c["rel_ppl_ci"][1]


def dotrow(ax, names, comp, title, ref_label, colors=None):
    """horizontal point + CI rows, sorted as given."""
    ys = np.arange(len(names))[::-1]
    for y, n in zip(ys, names):
        if n not in comp:
            continue
        m, lo, hi = pct(comp[n])
        col = (colors or {}).get(n, C[fam(n)])
        ax.plot([lo, hi], [y, y], color=col, lw=1.6, solid_capstyle="round")
        ax.plot(m, y, "o", color=col, ms=6, mec="white", mew=1.0)
    ax.set_yticks(ys)
    ax.set_yticklabels(names)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel(f"relative PPL vs {ref_label} (%)  [95% document-bootstrap CI]")
    ax.set_title(title, fontsize=9.5, loc="left")
    ax.grid(axis="y", visible=False)


# ------------------------------------------------------------------------------------------------ fig 2
def fig02():
    sc = lj(AN / "screen.json")
    t1 = lj(AN / "train1b_dev5.json")
    if not need("fig02_injection", sc):
        return
    names = ["S256", "R1-0.1", "R1-0.25", "R1-0.5", "R1-1.0", "R2", "R6r", "R6n", "R3", "R6c", "R5", "R7s2", "R7c2", "R7c1"]
    cf = lj(AN / "confirm.json")
    ncol = 1 + bool(t1) + bool(cf)
    fig, axes = plt.subplots(1, ncol, figsize=(5.2 * ncol, 4.6), squeeze=False)
    dotrow(axes[0, 0], names, sc["vs_A4"], "(a) 100M tokens, seed 0, dev5 (exploratory)", "A4")
    if t1:
        P = t1["pairs"]
        rows, comp = [], {}
        for lab, key in (("S256 (3 seeds)", "S256 vs A4 (3 seeds)"), ("R3 (3 seeds)", "R3 vs A4 (3 seeds)")):
            if key in P:
                rows.append(lab)
                comp[lab] = P[key]
        for n in ("R1-0.25", "R6c", "R5", "R7c2"):
            k = f"{n} vs A4 (seed 0)"
            if k in P:
                rows.append(f"{n} (seed 0)")
                comp[f"{n} (seed 0)"] = P[k]
        cols = {r: C[fam(r.split()[0])] for r in rows}
        dotrow(axes[0, 1], rows, comp, "(b) 1B tokens, dev5 (seed-averaged where 3 seeds)", "A4", cols)
    if cf:
        # (c) confirmation: 3B models, seeds 3-5, seed-averaged per-document NLL; filled = confirm5 (primary),
        # open = cross5 (replication); small ticks = single seeds on confirm5
        ax = axes[0, -1]
        fz1 = lj(ROOT / "configs" / "pilot_v5" / "confirm_plan.json")
        p0 = fz1["selection"]["P0"]
        names = [n for n in ("S256", p0, "A3-FM-S", "B256", "A3-FM-B256")
                 if f"context: {n} vs A4 (3B)" in cf["comparisons"]]
        ys = np.arange(len(names))[::-1]
        for y, n in zip(ys, names):
            c = cf["comparisons"][f"context: {n} vs A4 (3B)"]
            col = C[fam(n)] if n != "A3-FM-S" else C["A3"]
            for st, dy, face in (("confirm5", 0.12, col), ("cross5", -0.12, "white")):
                m, lo, hi = pct(c[st])
                ax.plot([lo, hi], [y + dy, y + dy], color=col, lw=1.6, solid_capstyle="round")
                ax.plot(m, y + dy, "o", color=col, mfc=face, ms=6, mew=1.2)
            for v in c["confirm5"].get("per_seed_rel_ppl", []):
                ax.plot(100 * v, y + 0.12, "|", color=INK2, ms=7, mew=1.0)
        ax.set_yticks(ys)
        ax.set_yticklabels(names)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_xlabel("relative PPL vs A4 (%)  [95% document-bootstrap CI]")
        ax.set_title("(c) 3B tokens, seeds 3–5 — confirmation\n● confirm5 (primary)  ○ cross5  | single seeds",
                     fontsize=9.5, loc="left")
        ax.grid(axis="y", visible=False)
    save(fig, "fig02_injection")


# ------------------------------------------------------------------------------------------------ fig 3
def fig03():
    sc = lj(AN / "screen.json")
    if not need("fig03_hard_soft", sc):
        return
    v = sc["vs_S256"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    ax = axes[0]
    for pre, col, lab in (("HA", C["HA"], "anchor (1−g)·b + g·y"), ("HR", C["HR"], "residual (1−g)·x + g·y")):
        xs, ys, lo, hi = [0.0], [0.0], [0.0], [0.0]          # ε = 0 is S256 (identity, PILOT_V5_MODEL_AUDIT.md §4)
        for e in (0.05, 0.1, 0.25):
            n = f"{pre}-bm{e}"
            if n in v:
                m, a, b = pct(v[n])
                xs.append(e), ys.append(m), lo.append(a), hi.append(b)
        n = f"{pre}-0.5"
        if n in v:
            m, a, b = pct(v[n])
            xs.append(0.5), ys.append(m), lo.append(a), hi.append(b)
        ax.fill_between(xs, lo, hi, color=col, alpha=0.15, lw=0)
        ax.plot(xs, ys, "o-", color=col, label=lab, mec="white")
    ax.axhline(0, color=C["S"], lw=1, ls="--")
    ax.set_xlabel("ε  (g = 1−ε on dynamic, ε on static channels; ε = 0 is S256, ε = 0.5 is uniform g = 0.5)")
    ax.set_ylabel("relative PPL vs S256 (%)")
    ax.set_title("(a) hard → soft interpolation (bimodal gate)", loc="left", fontsize=9.5)
    ax.legend(fontsize=8)
    ax = axes[1]
    for pre, col in (("HA", C["HA"]), ("HR", C["HR"])):
        xs, ys, lo, hi = [], [], [], []
        for g in (0.25, 0.5, 0.75, 0.9):
            n = f"{pre}-{g}"
            if n in v:
                m, a, b = pct(v[n])
                xs.append(g), ys.append(m), lo.append(a), hi.append(b)
        if "A4" in v:
            m, a, b = pct(v["A4"])
            xs.append(1.0), ys.append(m), lo.append(a), hi.append(b)
        ax.fill_between(xs, lo, hi, color=col, alpha=0.15, lw=0)
        ax.plot(xs, ys, "o-", color=col, mec="white", label=pre)
    ax.axhline(0, color=C["S"], lw=1, ls="--")
    ax.text(1.0, ax.get_ylim()[1] * 0.92, "g = 1: A4", ha="right", fontsize=8, color=INK2)
    ax.set_xlabel("uniform g (same for all channels)")
    ax.set_title("(b) scalar mixing coefficient", loc="left", fontsize=9.5)
    ax = axes[2]
    others = ["HA-ls", "HR-ls", "HA-ls95", "HA-lc", "HR-lc", "HA-rp", "HR-rp", "HE-tok", "HE-tokd", "HE-cal", "HE-sqrt",
              "HR-rect"]
    dotrow(ax, others, v, "(c) learned / random / energy-matched", "S256")
    fig.suptitle("Hard vs soft boundary mixing — 100M tokens, seed 0, dev5 (exploratory; one run per point)", fontsize=10,
                 x=0.01, ha="left")
    save(fig, "fig03_hard_soft")


# ------------------------------------------------------------------------------------------------ fig 4
def fig04():
    sc = lj(AN / "screen.json")
    t1 = lj(AN / "train1b_dev5.json")
    cf = lj(AN / "confirm.json")
    if not need("fig04_overlap", sc):
        return
    v = sc["vs_A4"]
    ncol = 2 if (t1 or cf) else 1
    fig, axes = plt.subplots(1, ncol, figsize=(5.4 * ncol, 4.0), squeeze=False)
    ax = axes[0, 0]
    pts = [(1.0, "S256"), (0.75, "O75"), (0.5, "O50"), (0.25, "O25"), (0.0, "O0")]
    xs, ys, lo, hi = [], [], [], []
    for r, n in pts:
        if n in v:
            m, a, b = pct(v[n])
            xs.append(r), ys.append(m), lo.append(a), hi.append(b)
    ax.fill_between(xs, lo, hi, color=C["O"], alpha=0.15, lw=0)
    ax.plot(xs, ys, "o-", color=C["O"], mec="white", label="carry-over (main)")
    for r, n in ((0.5, "O50a"), (0.0, "O0a")):
        if n in v:
            m, a, b = pct(v[n])
            ax.errorbar(r + 0.02, m, yerr=[[m - a], [b - m]], fmt="s", color=C["Oa"], ms=6, capsize=0, label="anchor-reset" if n == "O50a" else None)
    for i, n in enumerate(("RM-step", "RM-indep", "RM-cyc4")):
        if n in v:
            m, a, b = pct(v[n])
            ax.errorbar(1.12 + 0.06 * i, m, yerr=[[m - a], [b - m]], fmt="D", color=C["RM"], ms=5, capsize=0,
                        label="random masks (no fixed ρ)" if i == 0 else None)
            ax.annotate(n.replace("RM-", ""), (1.12 + 0.06 * i, b), xytext=(0, 3), textcoords="offset points",
                        fontsize=7, color=INK2, ha="center")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("overlap ρ between the boundary-1 and boundary-2 dynamic sets (1 = S256)")
    ax.set_ylabel("relative PPL vs A4 (%)")
    ax.set_title("(a) 100M, seed 0, dev5 (exploratory)", loc="left", fontsize=9.5)
    ax.legend(fontsize=8)
    if ncol == 2:
        ax = axes[0, 1]
        src = "confirm5" if cf else "dev5"
        for i, (r, n) in enumerate(((1.0, "S256"), (0.5, "O50"), (0.0, "O0"))):
            if cf and f"C: S256 vs {n} (1B)" in cf.get("comparisons", {}):
                c = cf["comparisons"][f"C: S256 vs {n} (1B)"]["confirm5"]
                # plotted as the O-variant relative to S256 (sign flipped: positive = worse than S256)
                per = [-100 * p for p in c["per_seed_rel_ppl"]]
                m = -100 * c["rel_ppl"]
                lo, hi = -100 * c["rel_ppl_ci"][1], -100 * c["rel_ppl_ci"][0]
            elif t1 and n != "S256" and f"{n} vs S256 (3 seeds)" in t1["pairs"]:
                c = t1["pairs"][f"{n} vs S256 (3 seeds)"]
                per = [100 * p for p in c["per_seed_rel_ppl"]]
                m, lo, hi = pct(c)
            elif n == "S256":
                per, m, lo, hi = [0, 0, 0], 0, 0, 0
            else:
                continue
            ax.plot([r] * len(per), per, "o", color=C["O"], alpha=0.45, ms=5, mec="none")
            ax.errorbar(r, m, yerr=[[m - lo], [hi - m]], fmt="o", color=C["O"] if n != "S256" else C["S"], ms=8,
                        mec="white", capsize=0, lw=1.8)
        ax.axhline(0, color=C["S"], lw=1, ls="--")
        ax.set_xlabel("overlap ρ (1 = S256 = O100)")
        ax.set_ylabel("relative PPL vs S256 (%)")
        ax.set_title(f"(b) 1B tokens, seeds 0–2, {src} (dots = seeds)", loc="left", fontsize=9.5)
    save(fig, "fig04_overlap")


# ------------------------------------------------------------------------------------------------ fig 6
def fig06():
    sc = lj(AN / "screen.json")
    t1 = lj(AN / "train1b_dev5.json")
    if not need("fig06_lr", sc):
        return
    ncol = 2 if t1 else 1
    fig, axes = plt.subplots(1, ncol, figsize=(5.2 * ncol, 4.0), squeeze=False)
    ax = axes[0, 0]
    nll = sc["dev5_nll"]
    st = sc["status"]
    cols = {"A4": C["A"], "S256": C["S"], "R3": C["R"], "A3": C["A3"]}
    YT = 3.665                                         # values above are drawn as ▲ at the top with their value
    for i, (a, col) in enumerate(cols.items()):
        xs, ys = [], []
        for lr, n in ((1e-3, a), (1.5e-3, f"{a}-lr0.0015"), (2.5e-3, f"{a}-lr0.0025")):
            if n in nll and nll[n] > YT:                 # off-scale: dotted link + value, not part of the curve
                ax.plot([xs[-1], lr], [ys[-1], YT], ":", color=col, lw=1.5)
                ax.plot(lr, YT, "^", color=col, ms=8, clip_on=False)
                ax.annotate(f"{nll[n]:.3f} (off scale)", (lr, YT), xytext=(-8, -4), textcoords="offset points",
                            fontsize=7.5, color=INK2, ha="right", va="top")
            elif n in nll:
                xs.append(lr), ys.append(nll[n])
            elif st.get(n) == "DIVERGED":
                ax.plot(lr * (1 + 0.035 * (i - 1.5)), 3.645, "x", color=col, ms=8, mew=2)
        ax.plot(xs, ys, "o-", color=col, label=a, mec="white")
    ax.text(2.6e-3, 3.636, "× = stopped by the step-300 plateau rule (loss ≥ 7)", fontsize=7.5, color=INK2, ha="right")
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks([1e-3, 1.5e-3, 2.5e-3])
    ax.set_xticklabels(["1e-3", "1.5e-3", "2.5e-3"])
    ax.set_ylim(3.555, 3.67)
    ax.set_xlabel("peak learning rate")
    ax.set_ylabel("dev5 NLL")
    ax.set_title("(a) 100M tokens, seed 0 (exploratory)", loc="left", fontsize=9.5)
    ax.legend(fontsize=8)
    if t1:
        ax = axes[0, 1]
        lr5 = t1["rules"]["rule5_lr"]
        for a, col in cols.items():
            d = lr5.get(a, {}).get("dev5_nll", {})
            pts = sorted((float(k), v) for k, v in d.items() if v is not None)
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=col, label=a, mec="white")
            for k, v in d.items():
                if v is None:
                    ax.plot(float(k), ax.get_ylim()[1], "x", color=col, ms=8, mew=2)
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks([5e-4, 1e-3, 1.25e-3, 1.5e-3])
        ax.set_xticklabels(["5e-4", "1e-3", "1.25e-3", "1.5e-3"])
        ax.set_xlabel("peak learning rate")
        ax.set_ylabel("dev5 NLL")
        ax.set_title("(b) 1B tokens, seed 0", loc="left", fontsize=9.5)
        ax.legend(fontsize=8)
    save(fig, "fig06_lr")


# ------------------------------------------------------------------------------------------------ fig 11
def fig11():
    sc = lj(AN / "screen.json")
    if not need("fig11_complexity", sc):
        return
    classes = [("no extra parameters", ["S256", "O50", "O0", "HA-0.5", "HR-0.5", "HE-tok", "HE-cal", "HR-rect", "R1-0.1",
                                        "R1-0.25", "R1-0.5", "R1-1.0"]),
               ("1–2 scalars", ["HA-ls", "HR-ls", "R2", "R6r", "R6n", "R7s2"]),
               ("512–1024 per-channel", ["HA-lc", "HR-lc", "R3", "R6c", "R7c2", "R7c1"]),
               ("dense matrices (32K–524K)", ["B64", "B256", "R5"])]
    npar = {"R2": 1, "R6r": 1, "R6n": 1, "HA-ls": 1, "HR-ls": 1, "R7s2": 2, "HA-lc": 512, "HR-lc": 512, "R7c1": 512,
            "R3": 1024, "R6c": 1024, "R7c2": 1024, "B64": 32768, "B256": 131072, "R5": 524288}
    v = sc["vs_A4"]
    rows, ylab, seps, glabs = [], [], [], []
    y = 0
    for g, names in classes[::-1]:
        names = sorted([n for n in names if n in v], key=lambda n: -v[n]["rel_ppl"])
        for n in names:
            rows.append((y, n))
            ylab.append(f"{n}  ({npar.get(n, 0):,})" if n in npar else n)
            y += 1
        glabs.append((y - 0.35, g))                    # group title just above its top row
        seps.append(y + 0.15)
        y += 0.9
    fig, ax = plt.subplots(figsize=(6.6, 7.0))
    for (yy, n) in rows:
        m, lo, hi = pct(v[n])
        col = C[fam(n)]
        ax.plot([lo, hi], [yy, yy], color=col, lw=1.6, solid_capstyle="round")
        ax.plot(m, yy, "o", color=col, ms=6, mec="white", mew=1.0)
    ax.set_yticks([r[0] for r in rows])
    ax.set_yticklabels(ylab, fontsize=8)
    for yy, g in glabs:
        ax.text(1.9, yy, g, ha="right", va="center", fontsize=8.5, color=INK, fontweight="bold")
    for sy in seps[:-1]:
        ax.axhline(sy, color=GRID, lw=1.2)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.text(0.05, -0.9, "A4", fontsize=8, color=INK2)
    ax.set_xlim(-5.2, 2.0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("relative PPL vs A4 (%)  [95% document-bootstrap CI]")
    ax.set_title("Quality vs interface complexity — 100M, seed 0, dev5 (exploratory)\n"
                 "row label: extra interface parameters", loc="left", fontsize=9.5)
    save(fig, "fig11_complexity")


# ------------------------------------------------------------------------------------------------ fig 7
def curves(stage_dir, name, key):
    p = stage_dir / name / "evals.jsonl"
    if not p.exists():
        return None
    ev = [json.loads(l) for l in open(p)]
    return [(e["train_flops"], e[key]) for e in ev if key in e and "train_flops" in e]


def fig07():
    cf = lj(AN / "confirm.json")
    fz1 = lj(ROOT / "configs" / "pilot_v5" / "confirm_plan.json")
    if not need("fig07_matched_compute", fz1):
        return
    p0 = fz1["selection"]["P0"]
    V4 = ROOT / "results" / "pilot_v4" / "s24"
    V5 = RES / "train3b"
    series = [("A4", V4, C["A"]), ("S256", V4, C["S"]), (p0, V5, C["R"]), ("A3-FM-S", V5, C["A3"])]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.35, 1]})
    drawn = 0
    for a, d, col in series:
        for s in (3, 4, 5):
            c = curves(d, f"{a}-s{s}", "dev4_nll")
            if not c:
                continue
            c = [q for q in c if q[0] > 3e17]
            ax.plot([q[0] for q in c], [q[1] for q in c], "-", color=col, alpha=0.8, lw=1.4,
                    label=a if s == 3 else None)
            drawn += 1
    if not drawn:
        plt.close(fig)
        SKIPPED.append("fig07_matched_compute")
        return
    ax.set_xscale("log")
    ax.set_xlabel("training FLOPs")
    ax.set_ylabel("dev4 NLL (evaluated during training)")
    ax.set_title("(a) training curves (dev4, evaluated during training)", loc="left", fontsize=9.5)
    ax.legend(fontsize=8)
    # (b) final checkpoints on confirm5 (frozen evaluation): every model at its total training FLOPs
    fz2 = lj(ROOT / "configs" / "pilot_v5" / "confirm.json")
    flops_tok = {"A4": 598548480, "S256": 598548480, p0: 598548480, "B256": 601702400, "A3-FM-S": 473487360,
                 "A3-FM-B256": 473487360}
    toks = {"A3-FM-S": 3792371712, "A3-FM-B256": 3812360192}
    names = ["A4", "A3-FM-S", "A3-FM-B256", "S256", p0, "B256"]
    cols = {"A4": C["A"], "A3-FM-S": C["A3"], "A3-FM-B256": "#bbbbbb", "S256": C["S"], p0: C["R"], "B256": C["B"]}
    drew_b = False
    if fz2:
        outs = {m["name"]: m["out"] for m in fz2["models"]}
        for i, n in enumerate(names):
            v = []
            for s in (3, 4, 5):
                f = RES / outs.get(f"{n}-s{s}", "confirm") / f"{n}-s{s}" / "summary_final_confirm5_cross5.json"
                j = lj(f)
                if j:
                    v.append(j["confirm5_nll"])
            if not v:
                continue
            drew_b = True
            fl = flops_tok[n] * toks.get(n, 2999975936)
            bx.plot([i] * len(v), v, "o", color=cols[n], ms=5, alpha=0.6, mec="white")
            bx.plot([i - 0.25, i + 0.25], [np.mean(v)] * 2, "-", color=cols[n], lw=2.4)
            bx.annotate(f"{fl / 1e18:.3f}e18", (i, max(v)), xytext=(0, 6), textcoords="offset points", fontsize=6.5,
                        color=INK2, ha="center")
        bx.set_xticks(range(len(names)))
        bx.set_xticklabels(names, rotation=20)
        bx.set_ylabel("confirm5 NLL (final checkpoint)")
        bx.set_title("(b) final checkpoints, confirm5 (dots = seeds, bar = mean;\n label = total training FLOPs)",
                     loc="left", fontsize=9.5)
        bx.grid(axis="x", visible=False)
    if not drew_b:
        bx.set_visible(False)
    fig.suptitle("Matched-compute comparison — 3B-token runs, seeds 3–5", fontsize=10, x=0.01, ha="left")
    save(fig, "fig07_matched_compute")


# ------------------------------------------------------------------------------------------------ figs 5, 8, 9, 10
def fig08():
    me = lj(AN / "mechanism.json")
    if not need("fig08_probes", me):
        return
    tasks = [("P1_cur", "P1 current token"), ("P2_prev", "P2 previous token"), ("P3_next", "P3 next token"),
             ("P4_freq", "P4 frequency bucket"), ("P5_pos", "P5 position bucket")]
    fz1 = lj(ROOT / "configs" / "pilot_v5" / "confirm_plan.json")
    p0 = fz1["selection"]["P0"] if fz1 else "R3"
    models = [m for m in ("S256-s3", "A4-s3", "B256-s3", f"{p0}-s3") if m in me["probe"]]
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.0 * len(tasks), 3.6), sharey=False)
    groups = [("static", C["S"]), ("dynamic", C["HR"]), ("rand_a", "#bbbbbb"), ("rand_b", "#888888")]
    for ax, (t, lab) in zip(axes, tasks):
        w = 0.18
        for i, m in enumerate(models):
            acc = me["probe"][m]["acc"].get(t, {})
            st = "x2" if not m.startswith("A4") else "y2"
            for j, (g, col) in enumerate(groups):
                k = f"{st}|{g}"
                if k in acc:
                    ax.bar(i + (j - 1.5) * w, 100 * acc[k]["micro"], w * 0.92, color=col,
                           label=g if (i == 0 and t == "P1_cur") else None)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([m.split("-s")[0] for m in models])
        ax.set_title(lab, fontsize=9)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("probe-test accuracy at x₂ (%)  (A4: y₂)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Linear probes on 256-d channel groups — 3B models, seed 3 (other seeds in mechanism.json)", fontsize=10,
                 x=0.01, ha="left")
    save(fig, "fig08_probes")


def fig09():
    me = lj(AN / "mechanism.json")
    if not need("fig09_donor", me) or not me.get("donor"):
        if me is not None and not me.get("donor"):
            SKIPPED.append("fig09_donor")
        return
    order = ["S256", "A4", "R7c2", "R3", "B256"]
    models = [m for m in me["donor"] if m.split("-s")[0] in order]
    fams = sorted({m.split("-s")[0] for m in models}, key=order.index)
    fig, axes = plt.subplots(1, len(fams), figsize=(4.2 * len(fams), 3.8), squeeze=False, sharey=True)
    lab = {"D1": "same tok\nsim ctx", "D2": "same tok\ndiff ctx", "D3": "diff tok\nsim ctx", "D4": "diff tok\ndiff ctx"}
    for ax, f in zip(axes[0], fams):
        ms = [m for m in models if m.startswith(f + "-")]
        groups = [g for g in ("static", "dynamic", "rand_a") if f"D1|{g}" in me["donor"][ms[0]]["mean_dnll_pos"]]
        w = 0.8 / len(groups)
        for j, g in enumerate(groups):
            col = {"static": C["S"], "dynamic": C["HR"], "rand_a": "#999999"}[g]
            for i, dk in enumerate(("D1", "D2", "D3", "D4")):
                vals = [me["donor"][m]["mean_dnll_pos"][f"{dk}|{g}"] for m in ms]
                ax.bar(i + (j - (len(groups) - 1) / 2) * w, np.mean(vals), w * 0.92, color=col,
                       label=g if i == 0 else None)
                ax.plot([i + (j - (len(groups) - 1) / 2) * w] * len(vals), vals, "o", color=INK, ms=3)
        ax.set_xticks(range(4))
        ax.set_xticklabels([lab[d] for d in ("D1", "D2", "D3", "D4")], fontsize=8)
        if f == fams[0]:
            ax.set_ylabel("ΔNLL at the position (nats)")
        ax.set_title(f"{f}" + (" (static / dynamic = S256 halves, no split)" if f in ("R7c2", "R3") else ""),
                     fontsize=9, loc="left")
        ax.legend(fontsize=7.5)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Token identity × context donor intervention — confirm5 receivers, stat5 donors (bars = seed mean, dots = seeds)",
                 fontsize=10, x=0.01, ha="left")
    save(fig, "fig09_donor")


def fig10():
    me = lj(AN / "mechanism.json")
    if not need("fig10_dissociation", me):
        return
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    drawn = 0
    for m, g in me["probe"].items():
        gp = g.get("gaps", {})
        if "P1_cur" not in gp or gp["P1_cur"].get("x2") is None or "P3_next" not in gp or gp["P3_next"].get("x2") is None:
            continue
        lx = 100 * gp["P1_cur"]["x2"]["gap"]["diff"]
        cx = 100 * gp["P3_next"]["x2"]["gap"]["diff"]
        f = m.split("-s")[0]
        g1, g3 = gp["P1_cur"]["x2"]["gap"], gp["P3_next"]["x2"]["gap"]
        ax.errorbar(lx, cx, xerr=[[lx - 100 * g1["ci"][0]], [100 * g1["ci"][1] - lx]],
                    yerr=[[cx - 100 * g3["ci"][0]], [100 * g3["ci"][1] - cx]], fmt="o", color=C[fam(f)], ms=7,
                    mec="white", elinewidth=1.2, capsize=0)
        off = {"3": (6, -10), "4": (6, 5), "5": (-44, 5)}.get(m.rsplit("-s", 1)[-1], (4, 2))
        ax.annotate(m, (lx, cx), xytext=off, textcoords="offset points", fontsize=7, color=INK2)
        a4 = gp["P1_cur"]["x2"].get("a4_random_gap")
        a4c = gp["P3_next"]["x2"].get("a4_random_gap")
        if a4 and a4c:
            ax.plot(100 * a4["diff"], 100 * a4c["diff"], "x", color=INK, ms=7)
        drawn += 1
    if not drawn:
        plt.close(fig)
        SKIPPED.append("fig10_dissociation")
        return
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("lexical gap: static − dynamic, P1 accuracy at x₂ (points)")
    ax.set_ylabel("contextual gap: dynamic − static, P3 accuracy at x₂ (points)")
    ax.set_title("Static / dynamic double dissociation — 3B, seeds 3–5, x₂\n(bars = 95% document-bootstrap CI; "
                 "× = A4 random split, same seed)", loc="left", fontsize=9.5)
    save(fig, "fig10_dissociation")


def fig05():
    me = lj(AN / "mechanism_1b.json")
    if not need("fig05_overlap_specialization", me):
        return
    rows = []
    for rho, f in ((1.0, "S256"), (0.5, "O50"), (0.0, "O0")):
        for s in (0, 1, 2):
            g = me["probe"].get(f"{f}-s{s}", {}).get("gaps", {})
            if g.get("P1_cur", {}).get("x2") and g.get("P3_next", {}).get("x2"):
                rows.append((rho, 100 * g["P1_cur"]["x2"]["gap"]["diff"], 100 * g["P3_next"]["x2"]["gap"]["diff"]))
    if not rows:
        SKIPPED.append("fig05_overlap_specialization")
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for ax, k, lab in ((axes[0], 1, "lexical gap (static − dynamic, P1, x₂)"), (axes[1], 2, "contextual gap (dynamic − static, P3, x₂)")):
        ax.plot([r[0] for r in rows], [r[k] for r in rows], "o", color=C["O"], ms=7, mec="white")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlabel("overlap ρ (1 = S256)")
        ax.set_ylabel(f"{lab} (points)")
    fig.suptitle("Mask overlap and channel specialization — 1B models, seeds 0–2 (dots = seeds)", fontsize=10, x=0.01,
                 ha="left")
    save(fig, "fig05_overlap_specialization")


ALL = {"fig02": fig02, "fig03": fig03, "fig04": fig04, "fig05": fig05, "fig06": fig06, "fig07": fig07, "fig08": fig08,
       "fig09": fig09, "fig10": fig10, "fig11": fig11}

if __name__ == "__main__":
    for k in (sys.argv[1:] or list(ALL)):
        ALL[k]()
    print("skipped:", SKIPPED)
