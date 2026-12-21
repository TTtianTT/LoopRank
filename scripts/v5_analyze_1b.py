"""Stage 27-30 step 2 analysis (CPU): 1B runs on dev5 (selection set). Applies PILOT_V5_PLAN.md §11.1 rules 2, 3 and
5 (conditional seeds, LR choice) and reports dev5 comparisons (secondary / exploratory; the decisions use confirm5
after freeze 2).

Inputs  v5 runs: results/pilot_v5/train1b/<name>/perdoc_dev5_final.npz
        reused:  results/pilot_v5/reuse_1b/<v3-s18|v4-s23>-<name>/perdoc_dev5_final.npz
Output  results/pilot_v5/analysis/train1b_dev5.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looprank.pretrain.stats5 import boot_weights, compare_p, dump, run_perdoc  # noqa: E402

RES5 = ROOT / "results" / "pilot_v5"
REUSED = {"A4": "v3-s18", "A3": "v3-s18", "A3-FM": "v3-s18", "A2": "v3-s18", "B256": "v3-s18", "S256": "v4-s23",
          "D256": "v4-s23", "S128": "v4-s23", "S384": "v4-s23"}


def get(arch, seed, lr_tag=""):
    """per-doc dev5 of arch at seed (lr 1e-3 -> reused checkpoint when the arch is a v3/v4 one)."""
    n = f"{arch}{lr_tag}-s{seed}"
    if not lr_tag and arch in REUSED:
        p = RES5 / "reuse_1b" / f"{REUSED[arch]}-{n}" / "perdoc_dev5_final.npz"
        return run_perdoc(None, f"{REUSED[arch]}-{n}", "dev5", reuse="reuse_1b") if p.exists() else None
    p = RES5 / "train1b" / n / "perdoc_dev5_final.npz"
    if not p.exists():
        return None
    s = json.loads((RES5 / "train1b" / n / "summary.json").read_text())
    return run_perdoc("train1b", n, "dev5") if s["status"] == "COMPLETED" else None


def main():
    scr = json.loads((RES5 / "analysis" / "screen.json").read_text())
    sel = scr["selection"]
    nt = get("S256", 0)[1]
    W = boot_weights(len(nt))
    out = {"note": "dev5 = selection set; 1B = 1,006,632,960 tokens (A3-FM-S: 19,417 steps); secondary/exploratory",
           "nll": {}, "pairs": {}, "rules": {}}
    names = set()
    for d in (RES5 / "train1b").glob("*-s*"):
        names.add(d.name)
    for n in sorted(names):
        arch, s = n.rsplit("-s", 1)
        lr = ""
        if "-lr" in arch:
            arch, lr = arch.split("-lr")
            lr = f"-lr{lr}"
        p = get(arch, int(s), lr)
        out["nll"][n] = None if p is None else float(p[0].sum() / p[1].sum())
    for a in REUSED:
        for s in (0, 1, 2):
            p = get(a, s)
            if p is not None:
                out["nll"][f"{a}-s{s} (reused)"] = float(p[0].sum() / p[1].sum())

    def cmp(x, y, seeds, lx="", ly=""):
        xs = [get(x, s, lx) for s in seeds]
        ys = [get(y, s, ly) for s in seeds]
        if any(v is None for v in xs + ys):
            return None
        return compare_p(xs, ys, W)
    P = out["pairs"]
    # rule 2: other R variants at 1B seed 0 vs R3 seed 0
    r_other = [n for n in sel["to_1b_seed0_injection"]]
    P["rule2"] = {n: cmp(n, "R3", [0]) for n in r_other}
    trig2 = sorted([n for n, c in P["rule2"].items() if c is not None and c["rel_ppl"] < -0.002],
                   key=lambda n: P["rule2"][n]["rel_ppl"])
    out["rules"]["rule2_triggered"] = trig2
    out["rules"]["rule2_extra_seeds"] = trig2[:2]          # PLAN revision R4: at most the two best get seeds 1-2
    out["rules"]["rule2_not_run_budget"] = trig2[2:]
    # P0 = R3 or a rule-2 variant with seeds 0-2: lowest three-seed mean dev5 NLL (needs every seed)
    p0c = {}
    for n in ["R3"] + trig2[:2]:
        v = [get(n, s) for s in (0, 1, 2)]
        p0c[n] = None if any(x is None for x in v) else float(np.mean([x[0].sum() / x[1].sum() for x in v]))
    out["rules"]["P0_candidates_mean3_dev5"] = p0c
    out["rules"]["P0"] = (min(p0c, key=p0c.get) if all(x is not None for x in p0c.values()) else
                          "undetermined (seeds missing)")
    for n in trig2[:2]:
        c = cmp(n, "R3", [0, 1, 2])
        if c is not None:
            P[f"{n} vs R3 (3 seeds)"] = c
    # rule 3: best soft at 1B seed 0 vs S256 seed 0
    soft = sel["to_1b_seed0_soft"]
    P["rule3"] = {n: cmp(n, "S256", [0]) for n in soft}
    soft_ok = [n for n, c in P["rule3"].items() if c is not None]
    best_soft = min(soft_ok, key=lambda n: P["rule3"][n]["rel_ppl"]) if soft_ok else None
    out["rules"]["rule3_best_soft_1b"] = best_soft
    out["rules"]["rule3_extra_seeds"] = [best_soft] if best_soft and P["rule3"][best_soft]["rel_ppl"] <= 0.003 else []
    # rule 5: LR per architecture (seed 0): {0.5e-3, 1e-3, (1.25 | 1.5)e-3}
    lr5 = {}
    for a in ("A4", "S256", "R3", "A3"):
        cands = {"1e-3": get(a, 0)}
        for d in sorted((RES5 / "train1b").glob(f"{a}-lr*-s0")):
            tag = d.name[len(a):-3]
            cands[tag.replace("-lr", "")] = get(a, 0, tag)
        vals = {k: (None if v is None else float(v[0].sum() / v[1].sum())) for k, v in cands.items()}
        ok = {k: v for k, v in vals.items() if v is not None}
        best = min(ok, key=ok.get) if ok else None
        rel = {}
        for k, v in cands.items():
            if k != "1e-3" and v is not None and cands["1e-3"] is not None:
                rel[k] = compare_p([v], [cands["1e-3"]], W)
        lr5[a] = {"dev5_nll": vals, "best": best, "vs_1e-3": rel,
                  "best_beats_1e-3_by_0.3pct": bool(best and best != "1e-3" and rel[best]["rel_ppl"] <= -0.003)}
    out["rules"]["rule5_lr"] = lr5
    out["rules"]["R3_3b_lr"] = lr5["R3"]["best"] if lr5["R3"]["best_beats_1e-3_by_0.3pct"] else "1e-3"
    out["rules"]["P1b"] = (f"A4@{lr5['A4']['best']} x 3" if lr5["A4"]["best_beats_1e-3_by_0.3pct"] else
                           "overlap variant (O0 or O50, larger 1B gap to S256)")
    # dev5 comparisons (secondary / exploratory), three seeds where available
    for x, y in (("S256", "A4"), ("S256", "R3"), ("O50", "S256"), ("O0", "S256"), ("R3", "A4"), ("S256", "A3-FM"),
                 ("S256", "B256")):
        c = cmp(x, y, [0, 1, 2])
        if c is not None:
            P[f"{x} vs {y} (3 seeds)"] = c
    for n in sel["to_1b_seed0_injection"] + soft:
        for ref in ("S256", "A4"):
            c = cmp(n, ref, [0])
            if c is not None:
                P[f"{n} vs {ref} (seed 0)"] = c
    for a in ("A4", "S256", "R3", "A3"):
        for k in lr5[a]["dev5_nll"]:
            if k == "1e-3":
                continue
            for b in ("A4", "S256"):
                if b == a:
                    continue
                c = cmp(a, b, [0], f"-lr{k}", "")
                if c is not None:
                    P[f"{a}@{k} vs {b}@1e-3 (seed 0)"] = c
    if out["rules"]["P1b"].startswith("overlap"):
        g = {o: P.get(f"{o} vs S256 (3 seeds)", {}).get("rel_ppl") for o in ("O0", "O50")}
        g = {k: v for k, v in g.items() if v is not None}
        out["rules"]["P1b_overlap_variant"] = max(g, key=lambda k: abs(g[k])) if g else None
    dump(out, RES5 / "analysis" / "train1b_dev5.json")
    print(json.dumps(out["rules"], indent=1, default=str)[:4000])
    for k, c in P.items():
        if isinstance(c, dict) and c and "rel_ppl" in c:
            print(f"{k:40s} {c['rel_ppl'] * 100:+.2f}% [{c['rel_ppl_ci'][0] * 100:+.2f}, {c['rel_ppl_ci'][1] * 100:+.2f}] "
                  f"seeds {c['per_seed_rel_ppl']}")


if __name__ == "__main__":
    main()
