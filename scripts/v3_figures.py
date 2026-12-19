"""Pilot v3 figures 2–10 (CPU). Fig 1 is scripts/v3_fig_arch.py. Every panel is drawn only from result files that
exist; nothing is simulated. PDF + PNG into figures/v3/.

    scripts/v3_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "pilot_v3"
AN = RES / "analysis"
OUT = ROOT / "figures" / "v3"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = (0, 1, 2)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"A4": INK, "A3": "#666666", "A3-FM": "#666666", "A2": "#a0a0a0",
       "B16": "#7fb2ee", "B64": "#257de0", "B256": "#0d4f9e", "C64": "#f47230", "D64": "#00b894",
       "P1-r64": "#f2a600", "P2-r64": "#ee7fac", "P5-B64": "#6a4ce2",
       "C64const": "#c25417", "C64scale": "#f2a600", "D1-64": "#008a17", "D2-64": "#ec4647",
       "B32": "#5a9de8", "B128": "#1a64bd", "C32": "#f79a6b", "C128": "#b54c14"}
LS = {"A3-FM": "-.", "A3": "--", "A2": ":"}
LABEL = {"P1-r64": "P1 post-hoc PCA", "P2-r64": "P2 post-hoc learned", "P5-B64": "P5 late bottleneck",
         "B64": "B64 (P3 joint)", "D64": "D64 (P4 fixed random U)", "A3-FM": "A3-FM (=A4 FLOPs)"}
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
                     "lines.linewidth": 2.0, "lines.markersize": 6})


# label offsets (points) for crowded scatter panels: name -> (dx, dy, ha)
OFF_COST = {"A4": (-6, 3, "right"), "D64": (6, -2, "left"), "B64": (-6, -9, "right"), "C64": (6, 3, "left")}
OFF_TPUT = {"A4": (6, 3, "left"), "D64": (-6, 3, "right"), "B64": (6, -9, "left"), "C64": (-6, 3, "right")}


def lab(ax, c, x, y, off):
    dx, dy, ha = off.get(c, (5, 2, "left"))
    ax.annotate(c, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=INK, ha=ha)


def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", name)


def jl(p):
    return [json.loads(l) for l in open(p)] if p.exists() else []


def load_json(p):
    return json.loads(p.read_text()) if p.exists() else None


CONF = load_json(AN / "confirm.json")
DEC = load_json(AN / "decisions.json")
SCR = load_json(AN / "screen.json")


def done(cfg, s):
    p = RES / "s18" / f"{cfg}-s{s}" / "summary.json"
    return p.exists() and json.loads(p.read_text()).get("status") == "COMPLETED"


def s18_evals(cfg):
    return {s: jl(RES / "s18" / f"{cfg}-s{s}" / "evals.jsonl") for s in SEEDS if done(cfg, s)}


def per_seed_nll(cfg, set_):
    if not CONF or cfg not in CONF["table"] or set_ not in CONF["table"][cfg]:
        return None
    return CONF["table"][cfg][set_]


def cmpv(set_, x, ref):
    return CONF["comparisons"].get(f"{set_}|{x}_vs_{ref}") if CONF else None


# ------------------------------------------------------------------------------------------------ Fig 2
def fig2():
    cfgs = ["A2", "A3", "A4", "B16", "B64", "B256", "C64", "D64"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for c in cfgs + ["A3-FM"]:
        ys = []
        for s in SEEDS:
            L = jl(RES / "s18" / f"{c}-s{s}" / "log.jsonl") if done(c, s) else []
            if L:
                ys.append((np.array([r["tokens"] for r in L]), np.array([r["loss"] for r in L])))
        if not ys:
            continue
        n = min(len(y[0]) for y in ys)
        t = ys[0][0][:n] / 1e9
        m = np.mean([y[1][:n] for y in ys], 0)
        k = 20
        sm = np.convolve(m, np.ones(k) / k, mode="valid")
        ax[0].plot(t[k - 1:], sm, color=COL[c], ls=LS.get(c, "-"), lw=1.4, label=f"{c} (n={len(ys)})")
    ax[0].set_ylim(2.9, 4.2)
    ax[0].set_xlabel("training tokens (B)")
    ax[0].set_ylabel("training loss (nats/token, 20-log moving avg, seed mean)")
    ax[0].set_title("(a) training loss, Stage 18 (WSD: decay over the last 20 %)", fontsize=9, loc="left")
    ax[0].legend(fontsize=7, ncol=2)
    # (b) dev3 NLL minus A4 at the same eval point (same schedule), seed mean with min–max band
    ref = s18_evals("A4")
    for c in cfgs:
        if c == "A4":
            continue
        ev = s18_evals(c)
        common = sorted(set(ev) & set(ref))
        if not common:
            continue
        tags = [e["tag"] for e in ev[common[0]]]
        D, T = [], None
        for s in common:
            a = {e["tag"]: e for e in ref[s]}
            D.append([e["dev3_nll"] - a[e["tag"]]["dev3_nll"] for e in ev[s] if e["tag"] in a])
            T = [e["tokens"] / 1e9 for e in ev[s] if e["tag"] in a]
        D = np.array(D)
        ax[1].plot(T, D.mean(0), color=COL[c], ls=LS.get(c, "-"), marker="o", ms=3.5, label=f"{c} (n={len(common)})")
        if len(common) > 1:
            ax[1].fill_between(T, D.min(0), D.max(0), color=COL[c], alpha=0.12, lw=0)
    ax[1].axhline(0, color=INK, lw=1)
    ax[1].text(0.02, 0.005, "A4", color=INK, fontsize=8, transform=ax[1].get_yaxis_transform())
    ax[1].set_xscale("log")
    ax[1].set_xticks([0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0], ["0.05", "0.1", "0.2", "0.3", "0.5", "0.75", "1.0"])
    ax[1].minorticks_off()
    ax[1].set_xlabel("training tokens (B, log)")
    ax[1].set_ylabel("dev3 NLL − A4 dev3 NLL (nats)")
    ax[1].set_title("(b) validation NLL relative to A4 (band = seed min–max)", fontsize=9, loc="left")
    ax[1].legend(fontsize=7, ncol=2)
    save(fig, "fig2_loss_vs_tokens")


# ------------------------------------------------------------------------------------------------ Fig 3
def fig3():
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    if CONF:
        for j, set_ in enumerate(("confirm3", "cross3")):
            xs, ms, lo, hi = [], [], [], []
            for r in (16, 64, 256):
                c = cmpv(set_, f"B{r}", "A4")
                if not c:
                    continue
                x = r * (1.08 if j else 0.93)
                xs.append(x)
                ms.append(100 * c["seedavg"]["rel_ppl"])
                lo.append(100 * c["seedavg"]["rel_ppl_ci"][0])
                hi.append(100 * c["seedavg"]["rel_ppl_ci"][1])
                ax[0].scatter([x] * len(c["per_seed"]), [100 * v["rel_ppl"] for v in c["per_seed"].values()], s=14,
                              facecolor="white", edgecolor=COL["B64"] if j == 0 else INK2, zorder=3, lw=1)
            mk = "o" if j == 0 else "s"
            ax[0].errorbar(xs, ms, yerr=[np.array(ms) - lo, np.array(hi) - ms], color=COL["B64"] if j == 0 else INK2,
                           marker=mk, capsize=3, label=f"B_r vs A4, {set_} (seed-avg, 95 % CI; open = seeds)")
            ax[0].scatter([512], [0], color=INK, marker="D", zorder=4)
            for ref, ls in (("A3", "--"), ("A2", ":")):
                c = cmpv(set_, ref, "A4")
                if c and j == 0:
                    ax[0].axhline(100 * c["seedavg"]["rel_ppl"], color=COL[ref], ls=ls, lw=1.2)
                    ax[0].text(17, 100 * c["seedavg"]["rel_ppl"] + 0.05, f"{ref} (confirm3)", color=INK2, fontsize=8)
        ax[0].axhline(0, color=INK, lw=0.8)
        ax[0].text(400, 0.08, "A4 = r = d", fontsize=8, color=INK)
    ax[0].set_xscale("log", base=2)
    ax[0].set_xticks([16, 64, 256, 512], ["16", "64", "256", "512 (=A4)"])
    ax[0].set_xlabel("recurrent rank r (d = 512)")
    ax[0].set_ylabel("relPPL vs A4 (%)")
    ax[0].set_title("(a) Stage 18: 1B tokens, 3 seeds", fontsize=9, loc="left")
    ax[0].legend(fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 0.9))
    if SCR:
        t = SCR["vs_refs"]
        for fam, rs in (("B", (16, 32, 64, 128, 256)), ("C", (32, 64, 128))):
            xs = [r for r in rs if f"{fam}{r}-s0" in t]
            ys = [100 * t[f"{fam}{r}-s0"]["vs_A4"]["rel_ppl"] for r in xs]
            lo = [100 * t[f"{fam}{r}-s0"]["vs_A4"]["rel_ppl_ci"][0] for r in xs]
            hi = [100 * t[f"{fam}{r}-s0"]["vs_A4"]["rel_ppl_ci"][1] for r in xs]
            ax[1].errorbar(xs, ys, yerr=[np.array(ys) - lo, np.array(hi) - ys], marker="o", capsize=3,
                           color=COL["B64"] if fam == "B" else COL["C64"], label=f"{fam}_r (token gate)" if fam == "C" else "B_r")
        ax[1].scatter([512], [0], color=INK, marker="D", zorder=4)
        for ref, ls in (("A3", "--"), ("A2", ":")):
            v = t[f"{ref}-s0"]["vs_A4"]["rel_ppl"]
            ax[1].axhline(100 * v, color=COL[ref], ls=ls, lw=1.2)
            ax[1].text(17, 100 * v + 0.1, ref, color=INK2, fontsize=8)
        ax[1].axhline(0, color=INK, lw=0.8)
        ax[1].set_xscale("log", base=2)
        ax[1].set_xticks([16, 32, 64, 128, 256, 512], ["16", "32", "64", "128", "256", "512 (=A4)"])
        ax[1].set_xlabel("recurrent rank r")
        ax[1].set_ylabel("relPPL vs A4 (%)")
        ax[1].set_title("(b) screening (exploratory): 100M tokens, seed 0, dev3", fontsize=9, loc="left")
        ax[1].legend(fontsize=7)
    save(fig, "fig3_nll_vs_rank")


# ------------------------------------------------------------------------------------------------ Fig 4
def dotrow(ax, cfgs, set_, ref=None, scale=1.0, label_fmt="{:.3f}"):
    ys = np.arange(len(cfgs))[::-1]
    for y, c in zip(ys, cfgs):
        if ref is None:
            row = per_seed_nll(c, set_)
            if not row:
                continue
            m = row["seedavg_nll"]
            pts = list(row["per_seed_nll"].values())
            ax.scatter(pts, [y] * len(pts), s=18, facecolor="white", edgecolor=COL[c], lw=1.2, zorder=3)
            ax.scatter([m], [y], s=40, color=COL[c], zorder=4)
            ax.text(m, y + 0.22, label_fmt.format(m), ha="center", fontsize=7, color=INK)
        else:
            cv = cmpv(set_, c, ref)
            if not cv:
                continue
            m = scale * cv["seedavg"]["rel_ppl"]
            lo, hi = (scale * v for v in cv["seedavg"]["rel_ppl_ci"])
            ax.errorbar([m], [y], xerr=[[m - lo], [hi - m]], color=COL[c], marker="o", capsize=3, zorder=4)
            ax.scatter([scale * v["rel_ppl"] for v in cv["per_seed"].values()], [y] * len(cv["per_seed"]), s=18,
                       facecolor="white", edgecolor=COL[c], lw=1.2, zorder=3)
    ax.set_yticks(ys, [LABEL.get(c, c) for c in cfgs])


def fig4():
    if not CONF:
        return
    cfgs = ["A4", "P1-r64", "P2-r64", "P5-B64", "D64", "B64"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for j, set_ in enumerate(("confirm3", "cross3")):
        dotrow(ax[j], cfgs, set_)
        ax[j].set_xlabel(f"{set_} NLL (nats/token); filled: seed-avg, open: seeds")
        ax[j].set_title(f"({'ab'[j]}) r = 64: joint vs post-hoc vs late, {set_}", fontsize=9, loc="left")
    save(fig, "fig4_joint_vs_posthoc")


# ------------------------------------------------------------------------------------------------ Fig 5
def fig5():
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    if CONF:
        cfgs = ["C64", "D64", "A4"]
        for j, set_ in enumerate(("confirm3", "cross3")):
            ys = np.arange(len(cfgs))[::-1] + (0.15 if j == 0 else -0.15)
            for y, c in zip(ys, cfgs):
                cv = cmpv(set_, c, "B64") if c != "A4" else None
                if c == "A4":
                    cv0 = cmpv(set_, "B64", "A4")
                    if not cv0:
                        continue
                    m = -100 * cv0["seedavg"]["rel_ppl"]
                    lo, hi = (-100 * v for v in cv0["seedavg"]["rel_ppl_ci"][::-1])
                    pts = [-100 * v["rel_ppl"] for v in cv0["per_seed"].values()]
                else:
                    if not cv:
                        continue
                    m = 100 * cv["seedavg"]["rel_ppl"]
                    lo, hi = (100 * v for v in cv["seedavg"]["rel_ppl_ci"])
                    pts = [100 * v["rel_ppl"] for v in cv["per_seed"].values()]
                ax[0].errorbar([m], [y], xerr=[[m - lo], [hi - m]], color=COL[c], marker="o" if j == 0 else "s", capsize=3,
                               mfc=COL[c] if j == 0 else "white")
                ax[0].scatter(pts, [y] * len(pts), s=12, facecolor="white", edgecolor=COL[c], lw=1, zorder=3)
        ax[0].set_yticks(np.arange(len(cfgs))[::-1], ["C64 token gate", "D64 fixed random U", "A4 standard loop"])
        ax[0].axvline(0, color=COL["B64"], lw=1.2)
        ax[0].axvspan(-1, 1, color=GRID, alpha=0.5, lw=0)
        ax[0].text(0.05, 0.02, "B64", color=COL["B64"], fontsize=8, transform=ax[0].get_xaxis_transform())
        ax[0].set_xlabel("relPPL vs B64 (%)  (circle: confirm3, square: cross3; grey band = ±1 % equivalence bound)")
        ax[0].set_title("(a) Stage 18, 1B tokens, 3 seeds", fontsize=9, loc="left")
    if SCR:
        cfgs = ["C64", "C64const", "C64scale", "D64", "D1-64", "D2-64"]
        ys = np.arange(len(cfgs))[::-1]
        names = {"C64": "C64 token gate", "C64const": "C64 constant gate", "C64scale": "C64 multiplicative scale",
                 "D64": "D64 fixed random U", "D1-64": "D1 absolute state u = Uᵀy", "D2-64": "D2 no anchor x = UUᵀy"}
        for y, c in zip(ys, cfgs):
            pr = SCR["pairs"].get(f"{c}-s0__minus__B64-s0")
            if not pr:
                continue
            m = 100 * pr["rel_ppl"]
            lo, hi = (100 * v for v in pr["rel_ppl_ci"])
            ax[1].errorbar([m], [y], xerr=[[m - lo], [hi - m]], color=COL[c], marker="o", capsize=3)
            ax[1].text(m, y + 0.22, f"{m:+.2f}%", ha="center", fontsize=7)
        ax[1].set_yticks(ys, [names[c] for c in cfgs])
        ax[1].axvline(0, color=COL["B64"], lw=1.2)
        ax[1].set_xscale("symlog", linthresh=2)
        ax[1].set_xlabel("relPPL vs B64 (%), symlog")
        ax[1].set_title("(b) screening (exploratory): 100M tokens, seed 0, dev3", fontsize=9, loc="left")
    save(fig, "fig5_interface_variants")


# ------------------------------------------------------------------------------------------------ Fig 6 / 7
def cost_fig(xkey, xlabel, name, title):
    if not (CONF and DEC):
        return
    cfgs = ["A2", "A3", "A3-FM", "A4", "B16", "B64", "B256", "C64", "D64"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for c in cfgs:
        row = per_seed_nll(c, "confirm3")
        xs = []
        for s in SEEDS:
            p = RES / "s18" / f"{c}-s{s}" / "summary.json"
            if p.exists():
                sm = json.loads(p.read_text())
                xs.append((s, sm["train_flops_total"] if xkey == "flops" else sm["train_s"] / 3600))
        if not row or not xs:
            continue
        pts = [(x, row["per_seed_nll"][str(s)] if str(s) in row["per_seed_nll"] else row["per_seed_nll"].get(s)) for s, x in xs]
        pts = [p for p in pts if p[1] is not None]
        ax[0].scatter([p[0] for p in pts], [p[1] for p in pts], s=16, facecolor="white", edgecolor=COL[c], lw=1.2, zorder=3)
        mx = np.mean([p[0] for p in pts])
        ax[0].scatter([mx], [row["seedavg_nll"]], s=46, color=COL[c], marker="s" if c.startswith("A") else "o", zorder=4)
        lab(ax[0], c, mx, row["seedavg_nll"], OFF_COST)
    ax[0].set_xlabel(xlabel)
    ax[0].set_ylabel("confirm3 NLL (final checkpoint)")
    ax[0].set_title(f"(a) {title}: final models, 3 seeds (open) + seed-avg (filled)", fontsize=9, loc="left")
    for c in ["A2", "A3", "A3-FM", "A4", "B64", "B256"]:
        ev = s18_evals(c)
        if not ev:
            continue
        T = None
        Y = []
        for s, E in ev.items():
            st = [e for e in E if e["tag"] not in ("final",)]
            Y.append([e["dev3_nll"] for e in st])
            T = [(e["train_flops"] if xkey == "flops" else e["gpu_h_train"]) for e in st]
        n = min(len(y) for y in Y)
        ax[1].plot(T[:n], np.mean([y[:n] for y in Y], 0), color=COL[c], ls=LS.get(c, "-"), marker="o", ms=3, label=c)
    ax[1].set_xscale("log")
    ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[1].set_xlabel(xlabel + " (log)")
    ax[1].set_ylabel("dev3 NLL, stable phase (before decay), seed mean")
    ax[1].set_title("(b) stable-phase learning curves (exploratory)", fontsize=9, loc="left")
    ax[1].legend(fontsize=7, ncol=2)
    save(fig, name)


# ------------------------------------------------------------------------------------------------ Fig 8
INTV = ["S1_zero", "S2_global_mean", "S3_pos_mean", "S4_loop_mean", "S5_shuffle", "S6_earlier_pos", "S7_prev_loop",
        "S8_norm_random", "S9_same_token"]


def fig8():
    cfgs = [c for c in ("B16", "B64", "B256", "C64", "D64")
            if any((RES / "confirm" / "interventions" / f"{c}-s{s}__confirm3.json").exists() for s in SEEDS)]
    if not cfgs:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
    ys = np.arange(len(INTV))[::-1]
    off = np.linspace(-0.3, 0.3, len(cfgs))
    for k, c in enumerate(cfgs):
        recs = [load_json(RES / "confirm" / "interventions" / f"{c}-s{s}__confirm3.json") for s in SEEDS]
        recs = [r for r in recs if r]
        M = np.array([[r["summary"][f"{iv}|both"]["dnll"] for iv in INTV] for r in recs])
        ax[0].scatter(M.mean(0), ys + off[k], color=COL[c], s=26, zorder=4, label=f"{c} (n={len(recs)})")
        for row in M:
            ax[0].scatter(row, ys + off[k], s=8, facecolor="white", edgecolor=COL[c], lw=0.8, zorder=3)
        # derived ratios
        R = np.array([[r["summary"]["R_S5_shuffle"]["value"], max(r["summary"][f"Rec_{x}"]["value"] for x in ("S2_global_mean", "S3_pos_mean", "S4_loop_mean")),
                       r["summary"]["R_S9_same_token"]["value"]] for r in recs])
        for j in range(3):
            ax[1].scatter([R[:, j].mean()], [2 - j + off[k]], color=COL[c], s=26, zorder=4)
            ax[1].scatter(R[:, j], [2 - j + off[k]] * len(R), s=8, facecolor="white", edgecolor=COL[c], lw=0.8)
    ax[0].set_yticks(ys, [s.replace("_", " ", 1) for s in INTV])
    ax[0].axvline(0, color=INK, lw=0.8)
    ax[0].set_xlabel("ΔNLL vs original (nats), both boundaries, confirm3")
    ax[0].set_title("(a) state interventions (filled: seed mean; open: seeds)", fontsize=9, loc="left")
    ax[0].legend(fontsize=7, loc="center right")
    ax[1].set_yticks([2, 1, 0], ["R_shuffle", "Rec_max (S2/S3/S4)", "R_same_token"])
    for v, t in ((0.5, "0.5"), (0.8, "0.8")):
        ax[1].axvline(v, color=INK2, ls="--", lw=0.8)
    ax[1].set_xlim(0, 1.05)
    ax[1].set_xlabel("ratio of D_state (Decision E thresholds dashed)")
    ax[1].set_title("(b) derived ratios", fontsize=9, loc="left")
    save(fig, "fig8_interventions")


# ------------------------------------------------------------------------------------------------ Fig 9
def fig9():
    recs = {c: [load_json(RES / "confirm" / "interventions" / f"{c}-s{s}__confirm3.json") for s in SEEDS]
            for c in ("B16", "B64", "B256", "C64", "D64")}
    recs = {c: [r for r in v if r] for c, v in recs.items()}
    recs = {c: v for c, v in recs.items() if v}
    if not recs:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    if "C64" in recs:
        for t, ls in (("g1", "-"), ("g2", "--")):
            H = np.mean([r["structure"][t]["hist"] for r in recs["C64"]], 0)
            H = H / H.sum()
            edges = np.linspace(0, 1, len(H) + 1)
            ax[0].step(edges, np.append(H, H[-1]), where="post", color=COL["C64"], ls=ls,
                       label=f"C64 gate at boundary {t[1]} (mean {np.mean([r['structure'][t]['mean'] for r in recs['C64']]):.2f}, "
                             f"sat {100 * np.mean([r['structure'][t]['sat_lt05_gt95'] for r in recs['C64']]):.0f}%)")
        ax[0].set_xlabel("gate value g (per channel and token)")
        ax[0].set_ylabel("fraction")
        ax[0].set_title("(a) gate distribution, confirm3 (seed mean)", fontsize=9, loc="left")
        ax[0].legend(fontsize=7)
    for c, rr in recs.items():
        r = int(c[1:]) if c[0] in "BD" else 64
        er = [[x["structure"][f"z{t}"]["eff_rank_entropy"] for t in (1, 2)] for x in rr]
        er = np.array(er)
        for j, mk in enumerate(("o", "s")):
            ax[1].scatter([r * (0.93 if j == 0 else 1.07)] * len(er), er[:, j], facecolor="white", edgecolor=COL[c], s=14)
            ax[1].scatter([r * (0.93 if j == 0 else 1.07)], [er[:, j].mean()], color=COL[c], marker=mk, s=34,
                          label=f"{c}" if j == 0 else None)
    xx = np.array([12, 300])
    ax[1].plot(xx, xx, color=INK2, ls=":", lw=1)
    ax[1].text(150, 100, "eff. rank = r", color=INK2, fontsize=8)
    ax[1].set_xscale("log", base=2)
    ax[1].set_yscale("log", base=2)
    ax[1].set_xticks([16, 64, 256], ["16", "64", "256"])
    ax[1].set_yticks([8, 16, 32, 64, 128, 256], ["8", "16", "32", "64", "128", "256"])
    ax[1].set_xlabel("rank r (circle: z at boundary 1, square: boundary 2)")
    ax[1].set_ylabel("effective rank of z (spectral entropy)")
    ax[1].set_title("(b) effective latent rank, confirm3", fontsize=9, loc="left")
    ax[1].legend(fontsize=7)
    save(fig, "fig9_gate_and_rank")


# ------------------------------------------------------------------------------------------------ Fig 10
def fig10():
    if not CONF:
        return
    eff = load_json(RES / "confirm" / "efficiency.json")
    cfgs = ["A2", "A3", "A3-FM", "A4", "B16", "B64", "B256", "C64", "D64"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    pts = []
    for c in cfgs:
        row = per_seed_nll(c, "confirm3")
        gh = []
        for s in SEEDS:
            p = RES / "s18" / f"{c}-s{s}" / "summary.json"
            if p.exists():
                gh.append(json.loads(p.read_text())["train_s"] / 3600)
        if row and gh:
            pts.append((np.mean(gh), row["seedavg_nll"], c))
    for x, y, c in pts:
        ax[0].scatter([x], [y], color=COL[c], s=44, marker="s" if c.startswith("A") else "o", zorder=4)
        lab(ax[0], c, x, y, OFF_COST)
    fr = sorted(pts)
    front, best = [], np.inf
    for x, y, c in fr:
        if y < best:
            front.append((x, y))
            best = y
    ax[0].plot([p[0] for p in front], [p[1] for p in front], color=INK2, ls="--", lw=1, zorder=2)
    ax[0].set_xlabel("measured training GPU-h per model (B300, compile; excl. eval)")
    ax[0].set_ylabel("confirm3 NLL (seed-averaged model)")
    ax[0].set_title("(a) training cost vs quality (dashed: Pareto front)", fontsize=9, loc="left")
    if eff:
        pts2 = []
        for x, y, c in pts:
            key = "A3" if c == "A3-FM" else c
            if key in eff["archs"]:
                pts2.append((eff["archs"][key]["fwd_bs64"]["tokens_per_s"] / 1e6, y, c))
        for x, y, c in pts2:
            ax[1].scatter([x], [y], color=COL[c], s=44, marker="s" if c.startswith("A") else "o", zorder=4)
            lab(ax[1], c, x, y, OFF_TPUT)
        fr = sorted(pts2, key=lambda p: -p[0])
        front, best = [], np.inf
        for x, y, c in fr:
            if y < best:
                front.append((x, y))
                best = y
        ax[1].plot([p[0] for p in front], [p[1] for p in front], color=INK2, ls="--", lw=1)
        ax[1].set_xlabel("teacher-forced forward, batch 64 × 512 (M tokens/s; not decoding speed)")
        ax[1].set_ylabel("confirm3 NLL")
        ax[1].set_title("(b) inference throughput vs quality", fontsize=9, loc="left")
    save(fig, "fig10_pareto")


if __name__ == "__main__":
    only = sys.argv[1:]
    for n, f in (("2", fig2), ("3", fig3), ("4", fig4), ("5", fig5),
                 ("6", lambda: cost_fig("flops", "estimated training FLOPs", "fig6_nll_vs_flops", "estimated training FLOPs")),
                 ("7", lambda: cost_fig("gpuh", "measured training GPU-h", "fig7_nll_vs_gpuh", "actual GPU-hours")),
                 ("8", fig8), ("9", fig9), ("10", fig10)):
        if not only or n in only:
            f()
