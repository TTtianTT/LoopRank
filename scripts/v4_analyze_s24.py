"""Stage 24 analysis (CPU): 3B-token long training, seeds 3–5 (PILOT_V4_PLAN.md §6, §9, §10; R3).

Confirmatory part (only after the freeze configs/pilot_v4/confirm.json is pushed and the confirm job has verified the
hashes): Decisions B, C, D on confirm4 (3B final checkpoints), cross4 as the second corpus, and the 1B pieces
(Decision E.1: S256 vs A2 at 1B on confirm4; Decision B fallback at 1B).
Descriptive part (dev4): learning curves, relative NLL vs tokens (stable and decay points labelled separately),
equal-FLOPs and equal-GPU-time comparisons by interpolation inside the observed stable range (no extrapolation),
tokens / FLOPs / GPU-h to reach target NLLs, ranking changes, optimisation statistics from the training logs, data
accounting.

Inputs: results/pilot_v4/s24/<name>/..., results/pilot_v4/confirm/<name>/perdoc_{confirm4,cross4}_final.npz,
results/pilot_v4/analysis/s23_selection.json, manifests/pilot_v4/data_manifest.json
Outputs: results/pilot_v4/analysis/s24.json (descriptive), results/pilot_v4/analysis/confirm.json (decisions)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looprank.pretrain.stats4 import boot_weights, compare, dump, nll, tost  # noqa: E402

RES4 = ROOT / "results" / "pilot_v4"
AN = RES4 / "analysis"
SEEDS = (3, 4, 5)
FPT = {"A4": 598_548_480, "S256": 598_548_480, "A3": 473_487_360, "B256": 601_702_400}


def cfg_key(name):
    return "A3" if name.startswith("A3") else name


def load_run(name, s):
    d = RES4 / "s24" / f"{name}-s{s}"
    if not (d / "summary.json").exists():
        return None
    sm = json.loads((d / "summary.json").read_text())
    if sm["status"] != "COMPLETED":
        return {"status": sm["status"]}
    ev = [json.loads(l) for l in open(d / "evals.jsonl")]
    lg = [json.loads(l) for l in open(d / "log.jsonl")] if (d / "log.jsonl").exists() else []
    cfg = json.loads((d / "config.json").read_text())
    return {"status": "COMPLETED", "summary": sm, "evals": ev, "log": lg, "dir": d,
            "decay_start": int(round(cfg["steps"] * (1 - cfg["decay_frac"])))}


def perdoc(name, s, st, src="confirm", tag="final"):
    p = (RES4 / src / f"{name}-s{s}" / f"perdoc_{st}_{tag}.npz") if src else (RES4 / "s24" / f"{name}-s{s}" / f"perdoc_{st}_{tag}.npz")
    if not p.exists():
        return None
    z = np.load(p)
    return z["nll_doc"], z["ntok_doc"]


def interp_log(xs, ys, x):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if len(xs) < 2 or x < xs.min() or x > xs.max():
        return None
    o = np.argsort(xs)
    return float(np.interp(np.log(x), np.log(xs[o]), ys[o]))


def stable_curve(run, key="dev4_nll"):
    """[(tokens, nll, train_s)] for eval points in the stable phase (tag not 'final' and tokens <= stable_end)."""
    ev = run["evals"]
    se = [e for e in ev if e["tag"] == "stable_end"]
    lim = se[0]["tokens"] if se else min(e["tokens"] for e in ev if e["tag"] == "final")
    return [(e["tokens"], e[key], e["train_s"]) for e in ev if e["tokens"] <= lim and key in e and e["tag"] != "final"]


def tokens_to_reach(curve, target):
    """first crossing of `target` on the stable curve (linear interpolation in log tokens); None if never reached."""
    for (t0, y0, s0), (t1, y1, s1) in zip(curve, curve[1:]):
        if y0 >= target >= y1:
            f = (y0 - target) / (y0 - y1) if y0 != y1 else 0.0
            lt = np.log(t0) + f * (np.log(t1) - np.log(t0))
            return float(np.exp(lt)), float(s0 + f * (s1 - s0))
    return None


def descriptive(runs, sel):
    out = {"curves": {}, "rel_vs_A4": {}, "equal_flops": {}, "equal_gpu_time": {}, "targets": {}, "ranking": {},
           "optim": {}, "data": {}}
    names = [n for n in runs if runs[n]]
    for n in names:
        for s, r in runs[n].items():
            if not r or r.get("status") != "COMPLETED":
                continue
            out["curves"][f"{n}-s{s}"] = [{"tokens": e["tokens"], "tag": e["tag"], "dev4_nll": e.get("dev4_nll"),
                                           "dev3_nll": e.get("dev3_nll"), "train_s": e["train_s"],
                                           "train_flops": e.get("train_flops"),
                                           "phase": "decay" if e["step"] > r["decay_start"] else "stable"}
                                          for e in r["evals"]]
            lg = r["log"]
            st = [l for l in lg if l["step"] <= r["decay_start"]]
            out["optim"][f"{n}-s{s}"] = {
                "clip_frac_mean_stable": float(np.mean([l["clip_frac"] for l in st if l.get("clip_frac") is not None])) if st else None,
                "loss_var_mean_stable": float(np.mean([l["loss_var"] for l in st if l.get("loss_var") is not None])) if st else None,
                "gnorm_median_stable": float(np.median([l["gnorm"] for l in st])) if st else None,
                "gnorm_max": float(max(l["gnorm"] for l in lg)) if lg else None,
                "train_s": r["summary"]["train_s"], "tokens_per_s": r["summary"]["tokens_per_s_train"],
                "peak_mem_gb": r["summary"]["peak_mem_gb"], "train_flops_total": r["summary"]["train_flops_total"]}
            m = r["summary"]["meta"]
            out["data"][f"{n}-s{s}"] = {"tokens_seen": r["summary"]["tokens_seen"], "n_train_windows": m["n_train_windows"],
                                        "windows_seen": r["summary"]["tokens_seen"] // 512,
                                        "epochs": r["summary"]["tokens_seen"] / 512 / m["n_train_windows"],
                                        "train_files": m.get("train_files"), "stream_tag": m.get("stream_tag")}
    # relative dev4 NLL vs A4 at each common eval point (paired by seed)
    for n in names:
        if n == "A4":
            continue
        pts, phases = {}, {}
        for s in SEEDS:
            ra, rx = runs.get("A4", {}).get(s), runs[n].get(s)
            if not ra or not rx or ra.get("status") != "COMPLETED" or rx.get("status") != "COMPLETED":
                continue
            ea = {(e["tokens"], e["tag"]): e for e in ra["evals"]}
            for e in rx["evals"]:
                k = (e["tokens"], e["tag"])
                if k in ea and "dev4_nll" in e:
                    kk = f"{e['tokens']}|{e['tag']}"
                    pts.setdefault(kk, []).append(float(np.expm1(e["dev4_nll"] - ea[k]["dev4_nll"])))
                    phases[kk] = ("decay" if e["step"] > rx["decay_start"] else "stable",
                                  "decay" if ea[k]["step"] > ra["decay_start"] else "stable")
        out["rel_vs_A4"][n] = {k: {"per_seed": v, "mean": float(np.mean(v)), "phase_x": phases[k][0], "phase_A4": phases[k][1]}
                               for k, v in pts.items()}
    # equal FLOPs / equal measured GPU time against the matched A3-FM (stable-phase interpolation only)
    fm = sel.get("fm_name")
    for n in names:
        if n in ("A4", fm) or n.startswith("A3") or fm not in runs:
            continue
        ef, eg = {}, {}
        for s in SEEDS:
            rx, rf = runs[n].get(s), runs[fm].get(s)
            if not rx or not rf or rx.get("status") != "COMPLETED" or rf.get("status") != "COMPLETED":
                continue
            cx, cf = stable_curve(rx), stable_curve(rf)
            for t, y, ts in cx:
                tf = t * FPT[cfg_key(n)] / FPT["A3"]
                yf = interp_log([c[0] for c in cf], [c[1] for c in cf], tf)
                if yf is not None:
                    ef.setdefault(str(t), []).append(float(np.expm1(y - yf)))
                yg = interp_log([c[2] for c in cf], [c[1] for c in cf], ts)
                if yg is not None:
                    eg.setdefault(str(t), []).append(float(np.expm1(y - yg)))
        out["equal_flops"][f"{n} vs {fm}"] = {k: {"per_seed": v, "mean": float(np.mean(v))} for k, v in ef.items()}
        out["equal_gpu_time"][f"{n} vs {fm}"] = {k: {"per_seed": v, "mean": float(np.mean(v))} for k, v in eg.items()}
    # targets: the seed-mean A4 stable-phase dev4 NLL at 1B and 2B tokens
    a4 = [runs["A4"][s] for s in SEEDS if (runs.get("A4", {}).get(s) or {}).get("status") == "COMPLETED"]
    for tt in (1_000_000_000, 2_000_000_000):
        vals = [interp_log([c[0] for c in stable_curve(r)], [c[1] for c in stable_curve(r)], tt) for r in a4]
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        target = float(np.mean(vals))
        rec = {"target_dev4_nll": target}
        for n in names:
            per = []
            for s in SEEDS:
                r = runs[n].get(s)
                if not r or r.get("status") != "COMPLETED":
                    continue
                hit = tokens_to_reach(stable_curve(r), target)
                per.append(None if hit is None else {"tokens": hit[0], "flops": hit[0] * FPT[cfg_key(n)], "gpu_h": hit[1] / 3600})
            rec[n] = per
        out["targets"][f"A4@{tt // 10**9}B"] = rec
    # ranking of seed-mean dev4 NLL at each common eval point
    common = None
    for n in names:
        for s in SEEDS:
            r = runs[n].get(s)
            if r and r.get("status") == "COMPLETED":
                ks = {(e["tokens"], e["tag"]) for e in r["evals"] if e["tokens"] <= 3_000_000_000 or e["tag"] == "final"}
                common = ks if common is None else common & ks
    for k in sorted(common or [], key=lambda x: x[0]):
        means = {}
        for n in names:
            v = [e["dev4_nll"] for s in SEEDS for e in (runs[n].get(s) or {}).get("evals", []) if (e["tokens"], e["tag"]) == k]
            if v:
                means[n] = float(np.mean(v))
        out["ranking"][f"{k[0]}|{k[1]}"] = sorted(means, key=means.get)
    return out


def decisions(runs, sel):
    """Pre-registered decisions B, C, D, E.1 on confirm4 / cross4 (PLAN §10)."""
    P, S, fm = sel["primary"], sel["secondary"], sel["fm_name"]
    res = {"primary": P, "secondary": S, "fm": fm, "pairs": {}, "decisions": {}}
    W = {}
    for st in ("confirm4", "cross4"):
        p = perdoc("A4", 3, st)
        if p is not None:
            W[st] = boot_weights(len(p[0]))

    def cmp(x, y, st, seeds=SEEDS, src="confirm"):
        xs = [perdoc(x, s, st, src) for s in seeds]
        ys = [perdoc(y, s, st, src) for s in seeds]
        if any(v is None for v in xs + ys) or st not in W:
            return None
        return compare(xs, ys, W[st], labels=[x, y])
    for st in W:
        for x, y in ((P, "A4"), (P, fm), ("S256", "B256"), (S, "A4"), (S, fm), (fm, "A4"), (P, S)):
            c = cmp(x, y, st)
            if c is not None:
                if {x, y} == {"S256", "B256"}:
                    c["tost_0.5"], c["tost_1.0"] = tost(c, 0.005), tost(c, 0.010)
                res["pairs"][f"3B|{st}|{x} vs {y}"] = c
        for x, y in (("S256", "A2"), ("S256", "B256"), ("S256", "A4"), ("S256", "A3-FM"), ("D256", "B256"), ("S256", "D256")):
            c = cmp(x, y, st, seeds=(0, 1, 2), src="confirm1b")
            if c is not None:
                if {x, y} == {"S256", "B256"}:
                    c["tost_0.5"], c["tost_1.0"] = tost(c, 0.005), tost(c, 0.010)
                res["pairs"][f"1B|{st}|{x} vs {y}"] = c
    g = res["pairs"].get

    def improve(c):
        return c is not None and c["rel_ppl_ci"][1] < 0 and c["n_x_better"] == c["n_seeds"] == 3
    # Decision C
    c, x = g(f"3B|confirm4|{P} vs A4"), g(f"3B|cross4|{P} vs A4")
    if c is None:
        res["decisions"]["C"] = "NOT AVAILABLE"
    elif improve(c) and c["rel_ppl"] <= -0.005 and x is not None and x["rel_ppl"] < 0:
        res["decisions"]["C"] = "ESTABLISHED"
    elif improve(c):
        res["decisions"]["C"] = "WEAKER EVIDENCE"
    else:
        res["decisions"]["C"] = "NO EVIDENCE"
    # Decision D
    c, x = g(f"3B|confirm4|{P} vs {fm}"), g(f"3B|cross4|{P} vs {fm}")
    if c is None:
        res["decisions"]["D"] = "NOT AVAILABLE"
    elif improve(c) and c["rel_ppl"] <= -0.003 and x is not None and x["rel_ppl"] < 0 and x["rel_ppl_ci"][1] < 0:
        res["decisions"]["D"] = "STRONG"
    elif c["rel_ppl_ci"][1] < 0:
        res["decisions"]["D"] = "WEAK"
    else:
        res["decisions"]["D"] = "NO EVIDENCE"
    # Decision B (3B if B256 and S256 both trained, else 1B)
    c = g("3B|confirm4|S256 vs B256") or g("3B|confirm4|B256 vs S256")
    scale = "3B"
    if c is None:
        c, scale = g("1B|confirm4|S256 vs B256"), "1B"
    if c is None:
        res["decisions"]["B"] = "NOT AVAILABLE"
    else:
        sign = 1 if c["labels"] == ["S256", "B256"] else -1
        rp = sign * c["rel_ppl"]
        lo, hi = sorted([sign * c["rel_ppl_ci"][0], sign * c["rel_ppl_ci"][1]])
        n_s_better = c["n_x_better"] if sign == 1 else c["n_seeds"] - c["n_x_better"]
        b = {"scale": scale, "rel_ppl_S256_vs_B256": rp, "ci95": [lo, hi], "equiv_0.5": c["tost_0.5"]["equivalent"],
             "equiv_1.0": c["tost_1.0"]["equivalent"]}
        if hi < 0 and n_s_better == 3:
            b["direction"] = "S256 better than B256"
        elif lo > 0 and n_s_better == 0:
            b["direction"] = "S256 worse than B256"
        else:
            b["direction"] = "no consistent difference"
        res["decisions"]["B"] = b
    # Decision E.1: S256 better than both endpoints (A4 at 3B by the C criteria, A2 at 1B)
    c3, c1 = g("3B|confirm4|S256 vs A4"), g("1B|confirm4|S256 vs A2")
    res["decisions"]["E1"] = ("ESTABLISHED" if improve(c3) and improve(c1) else
                              "NOT AVAILABLE" if (c3 is None or c1 is None) else "NOT ESTABLISHED")
    return res


def main():
    sel = json.loads((AN / "s23_selection.json").read_text())
    sel["fm_name"] = "A3-FM" if sel["primary"] == "S256" else "A3-FM-B256"
    runs = {n: {s: load_run(n, s) for s in SEEDS} for n in ("A4", "S256", "B256", "A3-FM", "A3-FM-B256")}
    runs = {n: v for n, v in runs.items() if any(v.values())}
    d = descriptive(runs, sel)
    d["selection"] = sel
    dump(d, AN / "s24.json")
    if "--confirm" in sys.argv:
        c = decisions(runs, sel)
        dump(c, AN / "confirm.json")
        for k, v in c["pairs"].items():
            print(f"{k:40s} {100 * v['rel_ppl']:+.3f}% [{100 * v['rel_ppl_ci'][0]:+.3f}, {100 * v['rel_ppl_ci'][1]:+.3f}] "
                  f"x better {v['n_x_better']}/{v['n_seeds']} per-seed {['%+.3f%%' % (100 * r) for r in v['per_seed_rel_ppl']]}")
        print(json.dumps(c["decisions"], indent=1))
    for n, v in d["rel_vs_A4"].items():
        print(n, {k: round(100 * x["mean"], 2) for k, x in v.items()})


if __name__ == "__main__":
    main()
