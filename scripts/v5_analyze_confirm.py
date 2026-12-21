"""Confirmation analysis (CPU): PILOT_V5_PLAN.md §11.2 Decisions A, B, C, D, F on confirm5 (primary) and cross5
(replication). Reads only checkpoints listed in configs/pilot_v5/confirm.json (freeze 2) and the selection frozen in
configs/pilot_v5/confirm_plan.json (freeze 1); verifies their sha256 first.

Inputs  results/pilot_v5/confirm/<name>/perdoc_{confirm5,cross5}_final.npz   (scripts/v5_eval.py --freeze ...)
Output  results/pilot_v5/analysis/confirm.json
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looprank.pretrain.stats5 import boot_weights, compare_p, decide_A, dump, holm, perdoc, tost  # noqa: E402

RES5 = ROOT / "results" / "pilot_v5"
FZ1 = ROOT / "configs" / "pilot_v5" / "confirm_plan.json"
FZ2 = ROOT / "configs" / "pilot_v5" / "confirm.json"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def main():
    fz1 = json.loads(FZ1.read_text())
    fz2 = json.loads(FZ2.read_text())
    for k, v in fz2["data"].items():
        assert sha(ROOT / v["file"]) == v["sha256"], f"data {k} changed after freeze 2"
    models = {m["name"]: m for m in fz2["models"]}
    out = {"freeze1_git": fz1.get("git_head_at_freeze"), "freeze2_git": fz2.get("git_head_at_freeze"),
           "note": "confirm5 primary, cross5 replication; bootstrap = documents (B = 2000) on seed-averaged per-document "
                   "NLL; per-seed values reported separately", "decisions": {}, "comparisons": {}}
    W = {}

    def pd_(name, set_):
        m = models[name]
        return perdoc(RES5 / m["out"] / name / f"perdoc_{set_}_final.npz")

    def cmp(x, y, seeds, set_):
        xs = [pd_(f"{x}-s{s}", set_) for s in seeds]
        ys = [pd_(f"{y}-s{s}", set_) for s in seeds]
        if set_ not in W:
            W[set_] = boot_weights(len(xs[0][1]))
        return compare_p(xs, ys, W[set_])

    def have(arch, seeds):
        return all(f"{arch}-s{s}" in models for s in seeds)
    C = out["comparisons"]
    D = out["decisions"]
    s3, s1 = [3, 4, 5], [0, 1, 2]
    # ------------------------------------------------------------------ Decision A (3B): S256 vs P0
    p0 = fz1["selection"]["P0"]
    if have("S256", s3) and have(p0, s3):
        a = {st: cmp("S256", p0, s3, st) for st in ("confirm5", "cross5")}
        C[f"A: S256 vs {p0} (3B)"] = a
        v = decide_A(a["confirm5"])
        rep = a["cross5"]["rel_ppl"] < 0 and a["cross5"]["rel_ppl_ci"][1] < 0
        if v["verdict"] == "x_better_strong" and not rep:
            v["verdict"] = "inconclusive (strong on confirm5, not replicated on cross5)"
        v["cross5_replicated"] = bool(rep)
        eq_cross = tost(a["cross5"], 0.003)["equivalent"]
        v["cross5_equivalent_0.3pct"] = bool(eq_cross)
        D["A"] = v
    else:
        D["A"] = {"verdict": "NOT RUN", "reason": "P0 or S256 3B checkpoints missing from freeze 2"}
    # 1B secondary for A: S256 vs R3 (3 seeds)
    if have("S256", s1) and have("R3", s1):
        C["A-secondary: S256 vs R3 (1B)"] = {st: cmp("S256", "R3", s1, st) for st in ("confirm5", "cross5")}
    # PLAN R6 (after freeze 1, before freeze 2 / any confirm5 read): 1B context for the selected P0 and the other
    # three-seed injection / reference models; reported only, no decision rule uses them
    for y in (p0, "R5", "A3-FM", "B256"):
        if y != "R3" and have("S256", s1) and have(y, s1) and f"A-secondary: S256 vs {y} (1B)" not in C:
            C[f"A-secondary: S256 vs {y} (1B)"] = {st: cmp("S256", y, s1, st) for st in ("confirm5", "cross5")}
    if have(p0, s1) and have("R3", s1) and p0 != "R3":
        C[f"context: {p0} vs R3 (1B)"] = {st: cmp(p0, "R3", s1, st) for st in ("confirm5", "cross5")}
    # ------------------------------------------------------------------ Decision B (1B): S256 vs soft controls
    soft = fz1["selection"]["soft_controls"]
    fam, ps = {}, {}
    for sname in soft:
        seeds = [s for s in s1 if f"{sname}-s{s}" in models]
        if not seeds:
            continue
        c = {st: cmp("S256", sname, seeds, st) for st in ("confirm5", "cross5")}
        fam[sname] = c
        ps[sname] = c["confirm5"]["p_two_sided"]
    hb = holm(ps)
    B = {}
    for sname, c in fam.items():
        v = decide_A(c["confirm5"])
        v["holm_p"] = hb[sname]
        v["n_seeds"] = c["confirm5"]["n_seeds"]
        if v["verdict"] == "x_better_strong" and hb[sname] >= 0.05:
            v["verdict"] = "inconclusive (Holm)"
        B[sname] = v
        C[f"B: S256 vs {sname} (1B)"] = c
    D["B"] = B
    # ------------------------------------------------------------------ Decision C (1B): O100 vs O50 / O0
    fam, ps = {}, {}
    for o in ("O50", "O0"):
        if have(o, s1) and have("S256", s1):
            fam[o] = {st: cmp("S256", o, s1, st) for st in ("confirm5", "cross5")}
            ps[o] = fam[o]["confirm5"]["p_two_sided"]
    hc = holm(ps)
    Cd = {}
    for o, c in fam.items():
        cc = c["confirm5"]
        better = cc["rel_ppl"] < 0 and cc["rel_ppl_ci"][1] < 0 and hc[o] < 0.05
        Cd[f"O100 vs {o}"] = {"rel_ppl": cc["rel_ppl"], "ci": cc["rel_ppl_ci"], "holm_p": hc[o],
                              "seeds_O100_better": cc["n_x_better"], "per_seed": cc["per_seed_rel_ppl"],
                              "O100_better": bool(better and cc["n_x_better"] == 3),
                              "cross5": {"rel_ppl": c["cross5"]["rel_ppl"], "ci": c["cross5"]["rel_ppl_ci"]},
                              "tost_0.3pct": tost(cc, 0.003)}
        C[f"C: S256 vs {o} (1B)"] = c
    if fam:
        r = [Cd[f"O100 vs {o}"]["rel_ppl"] for o in ("O50", "O0") if f"O100 vs {o}" in Cd]
        Cd["monotone_O100<O50<O0"] = bool(len(r) == 2 and r[1] < r[0] < 0)
    D["C"] = Cd
    # ------------------------------------------------------------------ Decision D (1B): LR robustness
    lr = fz1["selection"]["lr"]                   # {"A4": {"best": "1e-3", "lrs": [...]}, ...}
    Dd = {}
    if have("S256", s1) and have("A4", s1):
        c = {st: cmp("S256", "A4", s1, st) for st in ("confirm5", "cross5")}
        C["D(i): S256 vs A4 @1e-3 (1B)"] = c
        Dd["i_common_lr"] = {"rel_ppl": c["confirm5"]["rel_ppl"], "ci": c["confirm5"]["rel_ppl_ci"],
                             "per_seed": c["confirm5"]["per_seed_rel_ppl"]}

    def nm(a, l):
        return a if l == "1e-3" else f"{a}-lr{l}"
    per_lr, ps = {}, {}
    for l in lr["S256"]["lrs"]:
        if l in lr["A4"]["lrs"] and f"{nm('S256', l)}-s0" in models and f"{nm('A4', l)}-s0" in models:
            c = cmp(nm("S256", l), nm("A4", l), [0], "confirm5")
            per_lr[l] = c
            ps[l] = c["p_two_sided"]
    hd = holm(ps)
    Dd["iii_per_lr_seed0"] = {l: {"rel_ppl": c["rel_ppl"], "ci": c["rel_ppl_ci"], "holm_p": hd[l],
                                  "diverged": False} for l, c in per_lr.items()}
    bs, ba = lr["S256"]["best"], lr["A4"]["best"]
    if f"{nm('S256', bs)}-s0" in models and f"{nm('A4', ba)}-s0" in models:
        c = cmp(nm("S256", bs), nm("A4", ba), [0], "confirm5")
        Dd["ii_best_vs_best_seed0"] = {"S256_lr": bs, "A4_lr": ba, "rel_ppl": c["rel_ppl"], "ci": c["rel_ppl_ci"]}
    ok_each = all(v["ci"][1] < 0 for v in Dd["iii_per_lr_seed0"].values()) and bool(per_lr)
    ok_best = Dd.get("ii_best_vs_best_seed0", {}).get("ci", [0, 1])[1] < 0
    Dd["robust"] = bool(ok_each and ok_best and Dd.get("i_common_lr", {}).get("ci", [0, 1])[1] < 0)
    Dd["A4_best_explains_gap"] = bool(Dd.get("ii_best_vs_best_seed0", {}).get("rel_ppl", -1) >= 0)
    D["D"] = Dd
    # ------------------------------------------------------------------ Decision F (3B): S256 vs A3-FM-S
    if have("A3-FM-S", s3) and have("S256", s3):
        f = {st: cmp("S256", "A3-FM-S", s3, st) for st in ("confirm5", "cross5")}
        C["F: S256 vs A3-FM-S (3B)"] = f
        v = decide_A(f["confirm5"])
        v["cross5_replicated"] = bool(f["cross5"]["rel_ppl"] < 0 and f["cross5"]["rel_ppl_ci"][1] < 0)
        if v["verdict"] == "x_better_strong" and not v["cross5_replicated"]:
            v["verdict"] = "inconclusive (not replicated on cross5)"
        D["F"] = v
    else:
        D["F"] = {"verdict": "NOT RUN (A3-FM-S not trained); historical comparison with A3-FM-B256 stays qualified"}
    # ------------------------------------------------------------------ other 3B context (reused + new)
    # PLAN R7 (after freeze 2, before any confirm5 read): B256 / A3-FM-B256 vs A4, P0 vs A3-FM-S and B256 (report only)
    for x, y in (("S256", "A4"), ("S256", "B256"), ("S256", "A3-FM-B256"), (p0, "A4"), ("A3-FM-S", "A4"),
                 ("B256", "A4"), ("A3-FM-B256", "A4"), (p0, "A3-FM-S"), (p0, "B256")):
        if have(x, s3) and have(y, s3) and x != y:
            C[f"context: {x} vs {y} (3B)"] = {st: cmp(x, y, s3, st) for st in ("confirm5", "cross5")}
    dump(out, RES5 / "analysis" / "confirm.json")
    for k, c in C.items():
        cc = c["confirm5"] if "confirm5" in c else c
        print(f"{k:45s} confirm5 {cc['rel_ppl'] * 100:+.2f}% [{cc['rel_ppl_ci'][0] * 100:+.2f}, "
              f"{cc['rel_ppl_ci'][1] * 100:+.2f}] seeds {[round(v * 100, 2) for v in cc['per_seed_rel_ppl']]}")
    print(json.dumps(D, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
