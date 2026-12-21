"""Pilot v4 figures 2–11 (CPU). Fig 1 is scripts/v4_fig_arch.py. Every panel is drawn only from result files that
exist (nothing simulated, nothing extrapolated); a figure whose inputs are missing is skipped and reported.
PDF + PNG into figures/v4/.

    scripts/v4_figures.py [fig02 fig03 ...]
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "pilot_v4"
AN = RES / "analysis"
OUT = ROOT / "figures" / "v4"
OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"A4": INK, "A3": "#8c8c8c", "A3-FM": "#666666", "A3-FM-B256": "#666666", "A2": "#a0a0a0",
       "B": "#0d4f9e", "B256": "#0d4f9e", "Bu256": "#5a9de8", "B64": "#257de0",
       "D": "#00b894", "D256": "#00b894", "D64": "#00b894",
       "S": "#f47230", "S256": "#f47230", "S128": "#f79a6b", "S384": "#b54c14", "S64": "#f47230",
       "D1": "#008a17", "D2": "#ee7fac", "D2c": "#ec4647"}
LS = {"A3-FM": "-.", "A3-FM-B256": "-.", "A3": "--", "A2": ":"}
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
                     "lines.linewidth": 2.0, "lines.markersize": 6})
SKIPPED = []


def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.05)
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


# ------------------------------------------------------------------------------------------------ fig 2
def fig02():
    sc, s23 = lj(AN / "screen.json"), lj(AN / "s23.json")
    if not need("fig02_ratio", sc):
        return
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
    a = ax[0]
    for fam, lab in (("S", "S_r fixed coordinate split (0 params)"), ("B", "B_r learned U (d·r params)")):
        pts = sc["rank_curves"].get(f"dev4|{fam}", [])
        inner = [p for p in pts if 0 < p[0] < 512]
        if inner:
            r, _, rel = zip(*inner)
            a.plot(np.array(r) / 512, 100 * np.array(rel), color=COL[fam], marker="o", label=lab)
            ends = [p for p in pts if p[0] in (0, 512)]
            for e in ends:                           # dotted: no rank measured in between
                near = inner[0] if e[0] == 0 else inner[-1]
                a.plot([e[0] / 512, near[0] / 512], [100 * e[2], 100 * near[2]], color=COL[fam], ls=":", lw=1.0)
    for n, r in (("A2", 0), ("A4", 512)):
        if n in sc["table"]:
            a.scatter([r / 512], [100 * sc["table"][n]["dev4_vs_A4"]["rel_ppl"]], color=INK, s=40, zorder=5)
            a.annotate(n, (r / 512, 100 * sc["table"][n]["dev4_vs_A4"]["rel_ppl"]), xytext=(6 if r == 0 else -6, 4),
                       textcoords="offset points", fontsize=8, ha="left" if r == 0 else "right")
    pts = sc["rank_curves"].get("dev4|D", [])
    if pts:
        r, _, rel = zip(*pts)
        a.scatter(np.array(r) / 512, 100 * np.array(rel), color=COL["D"], marker="s", s=36, zorder=4, label="D_r fixed Haar U")
    for n, x in (("A3", None),):
        if n in sc["table"]:
            a.axhline(100 * sc["table"][n]["dev4_vs_A4"]["rel_ppl"], color=COL["A3"], ls="--", lw=1.2, label="A3 (3 loops)")
    a.axhline(0, color=INK, lw=0.8)
    a.set_xlabel("recurrent fraction r / d   (0 ≡ A2, 1 ≡ A4)")
    a.set_ylabel("dev4 relPPL vs A4 (%)")
    a.set_title("(a) 100M tokens, seed 0 (screening; exploratory)", fontsize=9.5, loc="left")
    a.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 0.92), framealpha=0.9)
    a.text(0.02, 0.03, "single runs; same-function reruns differ by up to 0.3 %", transform=a.transAxes, fontsize=7, color=INK2)
    a = ax[1]
    if s23 is not None:
        T = s23["table"]
        base = T.get("dev4|A4")
        if base:
            b = np.array(base["per_seed"])
            pts = [("A2", 0), ("S128", 128), ("S256", 256), ("S384", 384), ("A4", 512)]
            xs, ms = {}, {}
            for n, r in pts:
                v = T.get(f"dev4|{n}")
                if not v:
                    continue
                seeds = v["seeds"]
                rel = [100 * np.expm1(x - b[s]) for x, s in zip(v["per_seed"], seeds)]
                a.scatter([r / 512] * len(rel), rel, s=18, facecolor="white", edgecolor=COL["S"] if n[0] == "S" else INK2, zorder=3)
                xs[n], ms[n] = r / 512, np.mean(rel)
            inner = [n for n in ("S128", "S256", "S384") if n in xs]
            if inner:
                a.plot([xs[n] for n in inner], [ms[n] for n in inner], color=COL["S"], marker="o",
                       label="S_r (seed mean; open = per seed)")
                for e, near in (("A2", inner[0]), ("A4", inner[-1])):
                    if e in xs:
                        a.plot([xs[e], xs[near]], [ms[e], ms[near]], color=COL["S"], ls=":", lw=1.0)
            for e in ("A2", "A4"):
                if e in xs:
                    a.scatter([xs[e]], [ms[e]], color=INK, s=40, zorder=5)
                    a.annotate(e, (xs[e], ms[e]), xytext=(6 if e == "A2" else -6, 4), textcoords="offset points", fontsize=8,
                               ha="left" if e == "A2" else "right")
            for n, mk in (("B256", "^"), ("D256", "s")):
                v = T.get(f"dev4|{n}")
                if v:
                    rel = [100 * np.expm1(x - b[s]) for x, s in zip(v["per_seed"], v["seeds"])]
                    a.scatter([0.5] * len(rel), rel, marker=mk, s=22, facecolor="white", edgecolor=COL[n], zorder=3)
                    a.scatter([0.5], [np.mean(rel)], marker=mk, s=40, color=COL[n], zorder=4, label=f"{n} (3 seeds)")
            a.axhline(0, color=INK, lw=0.8)
            a.set_xlabel("recurrent fraction r / d")
            a.set_ylabel("dev4 relPPL vs A4, paired by seed (%)")
            nseed = {n: len(T[f"dev4|{n}"]["seeds"]) for n in ("S128", "S384") if f"dev4|{n}" in T}
            a.set_title(f"(b) 1B tokens (Stage 23; S128/S384: {min(nseed.values()) if nseed else 0} seeds)", fontsize=9.5,
                        loc="left")
            a.legend(fontsize=7.5)
    else:
        a.axis("off")
        a.text(0.5, 0.5, "Stage 23 not available", ha="center")
    save(fig, "fig02_ratio")


# ------------------------------------------------------------------------------------------------ fig 3
def fig03():
    sc, s23 = lj(AN / "screen.json"), lj(AN / "s23.json")
    if not need("fig03_learned_fixed", sc):
        return
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.0), gridspec_kw={"wspace": 0.9})
    a = ax[0]
    groups = [("r = 64", ["B64", "D64", "S64"]), ("r = 256", ["B256", "B256(v4)", "Bu256", "D256", "S256", "S256-first", "S256-interleave"])]
    y = 0
    yt, yl = [], []
    for g, names in groups:
        for n in names:
            v = sc["table"].get(n, {}).get("dev4_vs_A4")
            if not v:
                continue
            c = INK2 if n == "B256(v4)" else COL.get(n.split("-")[0], INK2)
            a.errorbar([100 * v["rel_ppl"]], [y], xerr=[[100 * (v["rel_ppl"] - v["rel_ppl_ci"][0])], [100 * (v["rel_ppl_ci"][1] - v["rel_ppl"])]],
                       color=c, marker="o", capsize=3)
            yt.append(y)
            yl.append({"B256(v4)": "B256 rerun, v4 code (same function)", "Bu256": "Bu256 (update form ≡ B256)"}.get(n, n) + f"  ({g})")
            y -= 1
        y -= 0.6
    a.set_yticks(yt, yl, fontsize=8)
    a.set_xlabel("dev4 relPPL vs A4 (%), 95 % doc-bootstrap CI")
    a.set_title("(a) 100M, seed 0 (B: learned U, D: fixed Haar U, S: coordinate split)", fontsize=9, loc="right")
    a = ax[1]
    if s23 is not None:
        y = 0
        yt, yl = [], []
        for key, lab in (("dev4|S256 vs B256", "S256 − B256"), ("dev4|S256 vs D256", "S256 − D256"), ("dev4|D256 vs B256", "D256 − B256"),
                         ("dev4|S256 vs A4", "S256 − A4"), ("dev4|B256 vs A4", "B256 − A4"), ("dev4|D256 vs A4", "D256 − A4"),
                         ("dev4|S256 vs A3-FM", "S256 − A3-FM (eq. FLOPs)"), ("dev4|B256 vs A3-FM", "B256 − A3-FM (eq. FLOPs)")):
            v = s23["pairs"].get(key)
            if not v:
                continue
            a.errorbar([100 * v["rel_ppl"]], [y], xerr=[[100 * (v["rel_ppl"] - v["rel_ppl_ci"][0])], [100 * (v["rel_ppl_ci"][1] - v["rel_ppl"])]],
                       color=INK, marker="o", capsize=3, zorder=4)
            a.scatter([100 * r for r in v["per_seed_rel_ppl"]], [y] * len(v["per_seed_rel_ppl"]), s=18, facecolor="white",
                      edgecolor=COL["S"], zorder=3)
            yt.append(y)
            yl.append(f"{lab}  ({v['n_x_better']}/{v['n_seeds']} better)")
            y -= 1
        a.axvline(0, color=INK2, lw=0.8)
        a.set_yticks(yt, yl, fontsize=8)
        a.set_xlabel("dev4 relPPL (%), seed-avg. 95 % CI; dots = per seed")
        a.set_title("(b) 1B, seeds 0–2 (Stage 23)", fontsize=9.5, loc="left")
    else:
        a.axis("off")
    save(fig, "fig03_learned_fixed")


# ------------------------------------------------------------------------------------------------ fig 4–7 (Stage 24 curves)
def _curves(s24):
    by = {}
    for k, pts in s24["curves"].items():
        n, s = k.rsplit("-s", 1)
        by.setdefault(n, {})[int(s)] = pts
    return by


def fig04():
    s24 = lj(AN / "s24.json")
    if not need("fig04_curves", s24):
        return
    by = _curves(s24)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for n, seeds in by.items():
        for s, pts in seeds.items():
            st = [p for p in pts if p["dev4_nll"] is not None]
            ax[0].plot([p["tokens"] / 1e9 for p in st], [p["dev4_nll"] for p in st], color=COL.get(n, INK2), ls=LS.get(n, "-"),
                       lw=0.8, alpha=0.5)
        toks = sorted({(p["tokens"], p["tag"]) for pts in seeds.values() for p in pts if p["dev4_nll"] is not None})
        ms = [(t / 1e9, np.mean([p["dev4_nll"] for pts in seeds.values() for p in pts if (p["tokens"], p["tag"]) == (t, g)]))
              for t, g in toks]
        ax[0].plot(*zip(*ms), color=COL.get(n, INK2), ls=LS.get(n, "-"), lw=1.8, label=f"{n} (n={len(seeds)})")
        # training loss (smoothed) from the logs
        for s in seeds:
            p = RES / "s24" / f"{n}-s{s}" / "log.jsonl"
            if p.exists():
                L = [json.loads(l) for l in open(p)]
                t = np.array([l["tokens"] for l in L]) / 1e9
                y = np.array([l["loss"] for l in L])
                k = 20
                if len(y) > k:
                    sm = np.convolve(y, np.ones(k) / k, mode="valid")
                    ax[1].plot(t[k - 1:], sm, color=COL.get(n, INK2), ls=LS.get(n, "-"), lw=0.9,
                               label=f"{n}" if s == min(seeds) else None)
    for a in ax:
        a.set_xscale("log")
        a.set_xlabel("training tokens (B)")
    ax[0].set_ylabel("dev4 NLL")
    ax[0].set_ylim(top=3.6)
    ax[1].set_ylabel("training loss (20-log moving average)")
    ax[1].set_ylim(2.6, 3.8)
    ax[0].set_title("(a) validation (dev4); thin = per seed", fontsize=9.5, loc="left")
    ax[1].set_title("(b) training loss", fontsize=9.5, loc="left")
    ax[0].legend(fontsize=7.5)
    ax[1].legend(fontsize=7.5)
    save(fig, "fig04_curves")


def fig05():
    s24 = lj(AN / "s24.json")
    if not need("fig05_rel_tokens", s24):
        return
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    for n, pts in s24["rel_vs_A4"].items():
        items = []
        for k, v in pts.items():
            t, tag = k.split("|")
            items.append((int(t), tag, v))
        items.sort()
        items = [(t, tag, v) for t, tag, v in items if v.get("phase_x") == v.get("phase_A4")]   # mixed-phase points dropped
        st = [(t / 1e9, 100 * v["mean"]) for t, tag, v in items if tag not in ("final",) and t <= _stable_end(s24, n)]
        dc = [(t / 1e9, 100 * v["mean"]) for t, tag, v in items if not (tag not in ("final",) and t <= _stable_end(s24, n))]
        if st:
            ax.plot(*zip(*st), color=COL.get(n, INK2), ls=LS.get(n, "-"), marker="o", label=f"{n} (stable phase)")
        if dc:
            ax.plot(*zip(*dc), color=COL.get(n, INK2), ls="none", marker="o", mfc="white", label=f"{n} (decay / final)")
        for t, tag, v in items:
            ax.scatter([t / 1e9] * len(v["per_seed"]), [100 * x for x in v["per_seed"]], s=6, color=COL.get(n, INK2), alpha=0.5)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("training tokens (B), one 3B schedule (intermediate points are NOT 1B-schedule results)")
    ax.set_ylabel("dev4 relPPL vs A4, paired by seed (%)")
    ax.legend(fontsize=7, loc="upper left")
    ax.text(0.99, 0.02, "dots = seeds; points where the two runs are in different LR phases are omitted\n"
            "(e.g. A3-FM at 2.5B: still stable while A4 decays)", transform=ax.transAxes, fontsize=6.5, color=INK2,
            ha="right", va="bottom")
    save(fig, "fig05_rel_tokens")


def _stable_end(s24, n):
    for k, pts in s24["curves"].items():
        if k.rsplit("-s", 1)[0] == n:
            se = [p["tokens"] for p in pts if p["tag"] == "stable_end"]
            if se:
                return se[0]
    return 1 << 62


def _cost_fig(name, xkey, xlab, scale):
    s24 = lj(AN / "s24.json")
    if not need(name, s24):
        return
    by = _curves(s24)
    fig, (ax, az) = plt.subplots(1, 2, figsize=(11.5, 3.9), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.3})
    for n, seeds in by.items():
        toks = sorted({(p["tokens"], p["tag"]) for pts in seeds.values() for p in pts})
        pts_m = []
        for t, g in toks:
            v = [p for pts in seeds.values() for p in pts if (p["tokens"], p["tag"]) == (t, g) and p["dev4_nll"] is not None]
            if len(v) == len(seeds) and all(p.get(xkey) is not None for p in v):
                pts_m.append((np.mean([p[xkey] for p in v]) * scale, np.mean([p["dev4_nll"] for p in v]), g))
        if not pts_m:
            continue
        st = [(x, y) for x, y, g in pts_m if g != "final"]
        fin = [(x, y) for x, y, g in pts_m if g == "final"]
        ax.plot(*zip(*st), color=COL.get(n, INK2), ls=LS.get(n, "-"), marker="o", ms=3.5, label=n)
        if fin:
            ax.scatter(*zip(*fin), color=COL.get(n, INK2), marker="*", s=90, zorder=5)
        # (b) final checkpoints on confirm4 (the pre-registered evaluation set), per seed and mean
        xs, ys = [], []
        for s, pts in seeds.items():
            f = [p for p in pts if p["tag"] == "final"]
            sm = lj(RES / "confirm" / f"{n}-s{s}" / "summary_final_confirm4_cross4.json")
            if f and sm and f[0].get(xkey) is not None:
                xs.append(f[0][xkey] * scale)
                ys.append(sm["confirm4_nll"])
        if xs:
            az.scatter(xs, ys, color=COL.get(n, INK2), s=14, alpha=0.6)
            az.scatter([np.mean(xs)], [np.mean(ys)], color=COL.get(n, INK2), marker="*", s=140, zorder=5,
                       edgecolor="white", linewidth=0.6)
            az.annotate(n, (np.mean(xs), np.mean(ys)), textcoords="offset points", xytext=(7, -3), fontsize=7.5, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel(xlab)
    ax.set_ylabel("dev4 NLL (seed mean)")
    ax.set_ylim(top=3.4)
    ax.legend(fontsize=7.5)
    ax.set_title("(a) dev4 learning curves (stable + decay eval points)", fontsize=9.5, loc="left")
    ax.text(0.01, 0.02, "★ = final (after decay); lines = observed eval points only", transform=ax.transAxes, fontsize=7, color=INK2)
    az.set_xlabel(xlab)
    az.set_ylabel("confirm4 NLL (final checkpoint)")
    az.set_title("(b) final checkpoints, confirm4 (dots = seeds, ★ = mean)", fontsize=9.5, loc="left")
    save(fig, name)


def fig06():
    _cost_fig("fig06_quality_flops", "train_flops", "training FLOPs (analytic, ×1e18)", 1e-18)


def fig07():
    _cost_fig("fig07_quality_gpuh", "train_s", "measured training GPU-hours (B300, excl. evaluation)", 1 / 3600)


# ------------------------------------------------------------------------------------------------ fig 8–9 (mechanism)
def _mech(name_prefix):
    d = RES / "mech"
    out = {}
    for p in sorted(d.glob(f"{name_prefix}-s*_all.json")) if d.exists() else []:
        out[p.stem.replace("_all", "")] = json.loads(p.read_text())
    return out


def fig08():
    M = {n: _mech(n) for n in ("S256", "B256", "A4")}
    if not need("fig08_interventions", M if any(M.values()) else None):
        return
    ivs = ["I1_static_zero", "I2_dyn_zero", "I3_static_posmean", "I4_dyn_posmean", "I5_static_shuffle", "I6_dyn_shuffle",
           "I7_static_from_block", "I8_dyn_keep_prev", "I8b_dyn_reset_h1", "I9_static_randnorm", "I10_dyn_randnorm",
           "I9e_static_add_equal_energy", "I10e_dyn_add_equal_energy", "I11s_static_same_token", "I11d_dyn_same_token",
           "I12s_static_earlier_pos", "I12d_dyn_earlier_pos"]
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.6), sharey=True)
    for a, w in zip(axs, ("b1", "b2", "both")):
        for j, (n, runs) in enumerate(M.items()):
            if not runs:
                continue
            vals = np.array([[r["interventions"]["per_intervention"][f"{i}@{w}"]["dnll"] for i in ivs] for r in runs.values()])
            y = np.arange(len(ivs)) + (j - 1) * 0.27
            a.barh(y, vals.mean(0), height=0.25, color=COL[n], label=f"{n} (n={len(runs)})")
            for row in vals:
                a.scatter(row, y, s=5, color=INK, zorder=3)
        a.set_xscale("symlog", linthresh=0.01)
        a.set_title(f"boundary {w}", fontsize=9.5, loc="left")
        a.set_xlabel("ΔNLL on confirm4 (nats/token)")
    axs[0].set_yticks(np.arange(len(ivs)), [i.replace("_", " ") for i in ivs], fontsize=7.5)
    axs[0].invert_yaxis()
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.04), frameon=False)
    fig.text(0.01, -0.02, "3B final checkpoints, seeds 3–5 (bars = seed mean, dots = seeds); symlog x-axis. "
             "A4: random equal-size channel split (control); B256: static = (I − P)x, dynamic = Px; S256: coordinate split. "
             "b1 / b2 = first / second constrained boundary.", fontsize=7, color=INK2)
    save(fig, "fig08_interventions")


def fig09():
    M = {n: _mech(n) for n in ("A4", "B256", "S256")}
    if not need("fig09_grad_alignment", M if any(M.values()) else None):
        return
    fig, axs = plt.subplots(1, 4, figsize=(13.5, 3.4), gridspec_kw={"width_ratios": [1, 1, 1, 1.3]})
    offd = {}
    for a, (n, runs) in zip(axs[:3], M.items()):
        if not runs:
            a.axis("off")
            continue
        C = np.mean([r["grads"]["cos_mean"] for r in runs.values()], 0)
        im = a.imshow(C, vmin=-0.2, vmax=1.0, cmap="Blues")
        for i in range(C.shape[0]):
            for j in range(C.shape[1]):
                a.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if C[i, j] > 0.6 else INK)
        a.set_xticks(range(C.shape[0]), [f"call {t + 1}" for t in range(C.shape[0])], fontsize=7)
        a.set_yticks(range(C.shape[0]), [f"call {t + 1}" for t in range(C.shape[0])], fontsize=7)
        a.grid(False)
        a.set_title(f"{n}: cos(g_i, g_j) (n={len(runs)})", fontsize=9, loc="left")
        offd[n] = [float(np.mean([v for i, row in enumerate(r["grads"]["cos_mean"]) for j, v in enumerate(row) if i < j]))
                   for r in runs.values()]
    a = axs[3]
    for k, (n, v) in enumerate(offd.items()):
        a.scatter([k + 0.12] * len(v), v, color=COL[n], s=24, zorder=3, label="3B final" if k == 0 else None)
        a.bar([k + 0.12], [np.mean(v)], color=COL[n], alpha=0.35, width=0.3)
        v1 = []
        for s in (3, 4, 5):
            g = lj(RES / "mech_1b" / f"{n}-s{s}_grads.json")
            if g:
                C1 = np.asarray(g["grads"]["cos_mean"])
                v1.append(float(C1[np.triu_indices(C1.shape[0], 1)].mean()))
        if v1:
            a.scatter([k - 0.22] * len(v1), v1, facecolor="white", edgecolor=COL[n], s=24, zorder=3,
                      label="1B-token ckpt (same runs)" if k == 0 else None)
    a.set_xticks(range(len(offd)), list(offd), fontsize=8)
    a.set_ylim(bottom=0)
    a.set_ylabel("mean off-diagonal cos")
    a.legend(fontsize=7, loc="upper right")
    a.set_title("mean cross-call alignment (dots = seeds)", fontsize=9, loc="left")
    fig.text(0.01, -0.03, "g_t = gradient contribution of shared-block call t to the shared parameters (independent copies per call; "
             "Σ_t g_t = total gradient within bf16 re-run noise); stat4, 8 batches × 32 × 512 per checkpoint. "
             "Heatmaps: 3B final checkpoints, mean over seeds 3–5.", fontsize=7, color=INK2)
    save(fig, "fig09_grad_alignment")


# ------------------------------------------------------------------------------------------------ fig 10 (efficiency)
def fig10():
    e = lj(AN / "efficiency.json")
    if not need("fig10_efficiency", e):
        return
    names = [n for n in ("A4", "A3", "B256", "Bu256", "D256", "S256", "S256-where") if n in e["archs"]]
    panels = [("train_tokens_per_s", "training tokens/s (bs 128×512)", 1e-3, "k tok/s"),
              ("fwd_bs256_tokens_per_s", "forward tokens/s (bs 256×512)", 1e-3, "k tok/s"),
              ("fwd_bs1_ms", "forward latency bs 1×512", 1, "ms"),
              ("decode_bs1", "KV-cache decode bs 1 (eager)", 1, "tok/s"),
              ("train_peak_above_resident_gb", "training step transient peak memory", 1, "GB")]
    fig, axs = plt.subplots(1, len(panels), figsize=(15, 3.4))
    for a, (k, title, sc, unit) in zip(axs, panels):
        for i, n in enumerate(names):
            A = e["archs"][n]
            if k == "decode_bs1":
                d = A.get("decode", {}).get("bs1")
                if not d:
                    continue
                m, lo, hi = d["decode_tokens_per_s_median"], d["range"][0], d["range"][1]
            else:
                t = A["timing"][k]
                m, lo, hi = t["median"] * sc, t["range"][0] * sc, t["range"][1] * sc
            a.bar([i], [m], color=COL.get(n.split("-")[0], INK2), alpha=0.85, width=0.65)
            a.errorbar([i], [m], yerr=[[m - lo], [hi - m]], color=INK, capsize=2, lw=1)
        a.set_axisbelow(True)
        a.set_xticks(range(len(names)), names, rotation=45, fontsize=7.5)
        a.set_title(title, fontsize=8.5, loc="left")
        a.set_ylabel(unit)
    fig.text(0.01, 0.005, f"{e['device']}, torch {e['torch']}; median over {e['rounds']} interleaved rounds, bars = range; "
             "teacher-forced throughput is not decode speed; memory = peak above the resident models/optimizers", fontsize=7, color=INK2)
    save(fig, "fig10_efficiency")


# ------------------------------------------------------------------------------------------------ fig 11 (confirmation)
def fig11():
    c = lj(AN / "confirm.json")
    if not need("fig11_confirmation", c):
        return
    panels = []
    for scale, title in (("3B", "(a) 3B tokens (Stage 24), seeds 3–5 — pre-registered tests"),
                         ("1B", "(b) 1B tokens (Stage 23 / v3 Stage 18), seeds 0–2")):
        comps = []
        for k in c["pairs"]:
            sc, st, pair = k.split("|")
            if sc == scale and pair not in comps and pair != "B256 vs S256":
                comps.append(pair)
        panels.append((scale, title, comps))
    h = [len(p[2]) for p in panels]
    fig, axs = plt.subplots(2, 1, figsize=(8.5, 0.42 * sum(h) + 2.8), gridspec_kw={"height_ratios": h, "hspace": 0.45})
    for ax, (scale, title, comps) in zip(axs, panels):
        for i, pair in enumerate(comps):
            for j, (st, mk) in enumerate((("confirm4", "o"), ("cross4", "s"))):
                v = c["pairs"].get(f"{scale}|{st}|{pair}")
                if not v:
                    continue
                y = -i + (0.15 if j == 0 else -0.15)
                ax.errorbar([100 * v["rel_ppl"]], [y], xerr=[[100 * (v["rel_ppl"] - v["rel_ppl_ci"][0])],
                                                             [100 * (v["rel_ppl_ci"][1] - v["rel_ppl"])]],
                            color=INK if j == 0 else INK2, marker=mk, capsize=3, mfc=INK if j == 0 else "white", ms=5,
                            label=st if i == 0 else None)
                ax.scatter([100 * r for r in v["per_seed_rel_ppl"]], [y] * len(v["per_seed_rel_ppl"]), s=12, color=COL["S"],
                           zorder=3, label="per seed" if (i == 0 and j == 0) else None)
        ax.axvline(0, color=INK2, lw=0.8)
        for x in (-0.5, 0.5):
            ax.axvline(x, color=GRID, lw=1.0, ls="--")
        ax.set_yticks([-i for i in range(len(comps))], comps, fontsize=8)
        ax.set_ylim(-len(comps) + 0.5, 0.5)
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.set_xlabel("relPPL (%)", fontsize=8)
    axs[0].legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.text(0.01, -0.01, "relPPL = exp(ΔNLL) − 1 on frozen final checkpoints; bars = 95 % paired document-bootstrap CI on "
             "seed-averaged NLL; dots = per-seed paired values; dashed = ±0.5 %", fontsize=7, color=INK2)
    save(fig, "fig11_confirmation")


ALL = {"fig02": fig02, "fig03": fig03, "fig04": fig04, "fig05": fig05, "fig06": fig06, "fig07": fig07, "fig08": fig08,
       "fig09": fig09, "fig10": fig10, "fig11": fig11}

if __name__ == "__main__":
    for k in (sys.argv[1:] or ALL):
        try:
            ALL[k]()
        except Exception as ex:                      # noqa: BLE001
            print("FAILED", k, repr(ex), flush=True)
            SKIPPED.append(k)
    print("skipped:", SKIPPED)
