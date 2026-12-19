"""Stage 16/17 analysis on dev3 (CPU): screening table, paired comparisons, equal-FLOP / equal-GPU-time comparisons
inside the stable phase, Stage 17 (joint vs post-hoc) exploratory comparison, and the pre-registered Stage 18
selection rules (PILOT_V3_PLAN.md §10). Also summarises the LR sweep.

Outputs: results/pilot_v3/analysis/{lrsweep,screen,selection}.json, screen_table.csv
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looprank.pretrain.stats3 import RES3, boot_weights, dump, load_perdoc, paired, r_depth, residual_reduction  # noqa: E402

AN = RES3 / "analysis"


def read_run(stage, name):
    d = RES3 / stage / name
    if not (d / "summary.json").exists():
        return None
    s = json.loads((d / "summary.json").read_text())
    ev = [json.loads(l) for l in open(d / "evals.jsonl")] if (d / "evals.jsonl").exists() else []
    cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
    return {"summary": s, "evals": ev, "cfg": cfg}


def lrsweep():
    out = {}
    d = RES3 / "lrsweep"
    if not d.exists():
        return None
    for p in sorted(d.iterdir()):
        r = read_run("lrsweep", p.name)
        if r is None or r["summary"]["status"] != "COMPLETED":
            continue
        arch, lr = p.name.split("-lr")
        out.setdefault(arch, {})[lr] = {"dev3_nll": r["evals"][-1]["dev3_nll"],
                                        "curve": [(e["tokens"], e["dev3_nll"]) for e in r["evals"]]}
    lrs = sorted(set(out.get("A4", {})) & set(out.get("B64", {})), key=float)
    mean = {lr: 0.5 * (out["A4"][lr]["dev3_nll"] + out["B64"][lr]["dev3_nll"]) for lr in lrs}
    best = min(mean, key=mean.get) if mean else None
    res = {"runs": out, "mean_A4_B64": mean, "lr_star": float(best) if best else None,
           "per_arch_best": {a: min(v, key=lambda k: v[k]["dev3_nll"]) for a, v in out.items()},
           "at_edge": best in (lrs[0], lrs[-1]) if best else None}
    dump(res, AN / "lrsweep.json")
    return res


def interp_curve(curve, x):
    """Linear interpolation in log(x) of NLL along a stable-phase curve [(x, nll)]; None outside the observed range."""
    xs = np.array([c[0] for c in curve], float)
    ys = np.array([c[1] for c in curve], float)
    if x < xs.min() or x > xs.max():
        return None
    return float(np.interp(np.log(x), np.log(xs), ys))


def main():
    lr = lrsweep()
    names = sorted(p.name for p in (RES3 / "screen").iterdir() if p.is_dir() and p.name != "interventions")
    runs = {n: read_run("screen", n) for n in names}
    runs = {n: r for n, r in runs.items() if r is not None}
    nll, ntok = {}, None
    table = {}
    for n, r in runs.items():
        try:
            a, t = load_perdoc("screen", n)
        except FileNotFoundError:
            continue
        nll[n] = a
        ntok = t
        s = r["summary"]
        row = {"dev3_nll": float(a.sum() / t.sum()), "dev3_ppl": float(np.exp(a.sum() / t.sum())), "status": s.get("status", s.get("mode"))}
        if "params" in s:
            row.update({"params_total": s["params"]["total"], "params_trainable": s["params"]["trainable"],
                        "train_flops_per_token": s["flops"]["train"], "tokens": s["tokens_seen"],
                        "train_flops_total": s["train_flops_total"], "train_gpu_h": s["train_s"] / 3600,
                        "wall_gpu_h": s["wall_s"] / 3600, "tokens_per_s": s["tokens_per_s_train"],
                        "peak_mem_gb": s["peak_mem_gb"], "arch": r["cfg"].get("arch")})
        if r["evals"]:
            stable = [e for e in r["evals"] if e["tag"] not in ("final",)]
            row["curve"] = [{"tag": e["tag"], "tokens": e["tokens"], "flops": e["train_flops"], "gpu_h": e["gpu_h_train"],
                             "nll": e["dev3_nll"]} for e in r["evals"]]
            row["stable_curve"] = [(e["tokens"], e["train_flops"], e["gpu_h_train"], e["dev3_nll"]) for e in stable]
            last = r["evals"][-1]
            row["diag_final"] = {k: v for k, v in last.items() if k.startswith(("norm_", "relupd", "g1", "g2", "orth"))}
        table[n] = row
    W = boot_weights(len(ntok))
    ref4, ref3 = nll.get("A4-s0"), nll.get("A3-s0")
    comp = {}
    for n in nll:
        c = {}
        if ref4 is not None:
            c["vs_A4"] = paired(ref4, nll[n], ntok, W)
        if ref3 is not None:
            c["vs_A3"] = paired(ref3, nll[n], ntok, W)
        if ref4 is not None and ref3 is not None and n not in ("A4-s0", "A3-s0"):
            c["R_depth"] = r_depth(ref4, ref3, nll[n], ntok, W)
        comp[n] = c
    pairs = [("B64-s0", "C64-s0"), ("B32-s0", "C32-s0"), ("B128-s0", "C128-s0"), ("C64const-s0", "C64-s0"),
             ("B64-s0", "C64const-s0"), ("B64-s0", "C64scale-s0"), ("B64-s0", "D64-s0"), ("B64-s0", "D1-64-s0"),
             ("B64-s0", "D2-64-s0"), ("A3-s0", "A4-s0"), ("A2-s0", "A3-s0"), ("P2-r64-s0", "B64-s0"),
             ("P1-r64-s0", "P2-r64-s0"), ("P5-B64-s0", "B64-s0"), ("D64-s0", "P2-r64-s0")]
    pc = {f"{b}__minus__{a}": paired(nll[a], nll[b], ntok, W) for a, b in pairs if a in nll and b in nll}
    # Stage 17 (exploratory, r = 64, seed 0)
    s17 = {}
    if all(k in nll for k in ("A4-s0", "P2-r64-s0", "B64-s0")):
        s17["joint_vs_posthoc_learned"] = residual_reduction(nll["A4-s0"], nll["P2-r64-s0"], nll["B64-s0"], ntok, W)
    if all(k in nll for k in ("A4-s0", "P1-r64-s0", "B64-s0")):
        s17["joint_vs_posthoc_pca"] = residual_reduction(nll["A4-s0"], nll["P1-r64-s0"], nll["B64-s0"], ntok, W)
    # equal-FLOP / equal-GPU-time (stable-phase interpolation within the observed range; exploratory)
    eq = {}
    if "A3-s0" in table:
        a3 = table["A3-s0"]["stable_curve"]
        for n, row in table.items():
            if "stable_curve" not in row or n == "A3-s0" or not n[0] in "ABCD":
                continue
            pts = []
            for tok, fl, gh, y in row["stable_curve"]:
                yf = interp_curve([(c[1], c[3]) for c in a3], fl)
                yg = interp_curve([(c[2], c[3]) for c in a3], gh)
                pts.append({"tokens": tok, "nll": y, "A3_nll_same_flops": yf, "A3_nll_same_gpu_h": yg})
            eq[n] = pts
    # Stage 18 selection rules (PILOT_V3_PLAN.md §10 + R1)
    sel = {"always": ["A4", "A3", "B64", "C64", "A3-FM", "A2"], "rules": {}}
    if "D64-s0" in nll and "B64-s0" in nll:
        rp = pc["D64-s0__minus__B64-s0"]["rel_ppl"]
        sel["rules"]["D64"] = {"relppl_D64_vs_B64": rp, "include": rp <= 0.05}
    if "C64-s0" in nll and "B64-s0" in nll:
        rp = pc["C64-s0__minus__B64-s0"]["rel_ppl"]
        sel["rules"]["C64const"] = {"relppl_C64_vs_B64": rp, "include": rp <= -0.005}
    ranks = [16, 32, 64, 128]
    rel = {r: comp.get(f"B{r}-s0", {}).get("vs_A4", {}).get("rel_ppl") for r in ranks}
    best = next((r for r in ranks if rel[r] is not None and rel[r] <= 0.01), None)
    rule = "<=1%"
    if best is None:
        best = next((r for r in ranks if rel[r] is not None and rel[r] <= 0.03), None)
        rule = "<=3%"
    sel["rules"]["best_B"] = {"relppl_vs_A4": rel, "selected_rank": best, "by": rule if best else "none",
                              "extra_config": (f"B{best}" if best and best != 64 else None)}
    sel["stage18"] = sel["always"] + [k for k in ("D64", "C64const") if sel["rules"].get(k, {}).get("include")] + \
        ([sel["rules"]["best_B"]["extra_config"]] if sel["rules"]["best_B"]["extra_config"] else [])
    dump({"table": table, "vs_refs": comp, "pairs": pc, "stage17_exploratory": s17, "equal_compute_exploratory": eq,
          "n_docs": len(ntok), "n_tokens": float(ntok.sum()), "lrsweep": lr}, AN / "screen.json")
    dump(sel, AN / "selection.json")
    with open(AN / "screen_table.csv", "w") as f:
        f.write("run,dev3_nll,dev3_ppl,relppl_vs_A4,relppl_lo,relppl_hi,dnll_vs_A3,dnll_vs_A3_lo,dnll_vs_A3_hi,params,"
                "train_flops,train_gpu_h,tokens_per_s,peak_mem_gb\n")
        for n, row in sorted(table.items(), key=lambda kv: kv[1]["dev3_nll"]):
            v4 = comp[n].get("vs_A4", {})
            v3 = comp[n].get("vs_A3", {})
            f.write(f"{n},{row['dev3_nll']:.5f},{row['dev3_ppl']:.3f},{v4.get('rel_ppl', np.nan):.5f},"
                    f"{v4.get('rel_ppl_ci', [np.nan, np.nan])[0]:.5f},{v4.get('rel_ppl_ci', [np.nan, np.nan])[1]:.5f},"
                    f"{v3.get('dnll', np.nan):.5f},{v3.get('dnll_ci', [np.nan, np.nan])[0]:.5f},"
                    f"{v3.get('dnll_ci', [np.nan, np.nan])[1]:.5f},{row.get('params_total', '')},"
                    f"{row.get('train_flops_total', '')},{row.get('train_gpu_h', '')},{row.get('tokens_per_s', '')},"
                    f"{row.get('peak_mem_gb', '')}\n")
    for n, row in sorted(table.items(), key=lambda kv: kv[1]["dev3_nll"]):
        v4 = comp[n].get("vs_A4", {})
        print(f"{n:16s} nll {row['dev3_nll']:.4f}  relPPL vs A4 {100 * v4.get('rel_ppl', np.nan):+.2f}% "
              f"[{100 * v4.get('rel_ppl_ci', [np.nan] * 2)[0]:+.2f}, {100 * v4.get('rel_ppl_ci', [np.nan] * 2)[1]:+.2f}]")
    print(json.dumps(sel, indent=1))
    print(json.dumps(s17, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "lr":
        print(json.dumps(lrsweep(), indent=1))
    else:
        main()
