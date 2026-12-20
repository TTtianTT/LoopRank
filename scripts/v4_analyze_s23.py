"""Stage 23 analysis (CPU): 1B-token architecture check on the v3 protocol, seeds 0–2 (PILOT_V4_PLAN.md §5).

Selection set dev4 (post-hoc evaluation of final checkpoints, identical for new and reused runs). confirm3 / cross3 are
historical re-check sets only (v3 used them for its confirmation). Applies the pre-registered Stage 24 candidate rule
(§5.3) and writes the comparability audit of the reused v3 runs.

Inputs: results/pilot_v4/s23/<name>/ (new runs), results/pilot_v3/s18/<name>/ (reused), post-hoc evaluations in
results/pilot_v4/s23_eval/<name>/ and results/pilot_v4/s23_eval_v3/<name>/ (dev4, and confirm3/cross3 for new runs),
results/pilot_v3/confirm/<name>/ (v3 confirm3/cross3 of reused runs).
Outputs: results/pilot_v4/analysis/{s23.json, s23_comparability.json, s23_selection.json}
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looprank.pretrain.stats4 import boot_weights, compare, dump, nll, tost  # noqa: E402

RES3, RES4 = ROOT / "results" / "pilot_v3", ROOT / "results" / "pilot_v4"
AN = RES4 / "analysis"
NEW = {"S256": [0, 1, 2], "D256": [0, 1, 2], "S128": [0, 1, 2], "S384": [0, 1, 2]}   # S128/S384 s1, s2: PLAN R5 (if run)
REUSE = {n: [0, 1, 2] for n in ("A4", "A3", "A3-FM", "A2", "B256", "B64", "B16", "D64", "C64")}
SETS = ("dev4", "dev3", "confirm3", "cross3")


def perdoc(name, seed, st):
    nm = f"{name}-s{seed}"
    if name in NEW:
        cands = [RES4 / "s23_eval" / nm / f"perdoc_{st}_final.npz", RES4 / "s23" / nm / f"perdoc_{st}_final.npz"]
    else:
        cands = [RES4 / "s23_eval_v3" / nm / f"perdoc_{st}_final.npz", RES3 / "s18" / nm / f"perdoc_{st}_final.npz",
                 RES3 / "confirm" / nm / f"perdoc_{st}_final.npz"]
    for p in cands:
        if p.exists():
            z = np.load(p)
            return z["nll_doc"], z["ntok_doc"]
    return None


def summary(name, seed):
    d = (RES4 / "s23" if name in NEW else RES3 / "s18") / f"{name}-s{seed}"
    if not (d / "summary.json").exists():
        return None
    return {"summary": json.loads((d / "summary.json").read_text()), "cfg": json.loads((d / "config.json").read_text()),
            "evals": [json.loads(l) for l in open(d / "evals.jsonl")]}


def comparability():
    keys = ("lr", "steps", "batch_seqs", "warmup", "decay_frac", "wd", "betas", "clip", "compile", "lm")
    rows = {}
    ref = {}
    for name, seeds in {**REUSE, **NEW}.items():
        for s in seeds:
            r = summary(name, s)
            if r is None:
                continue
            m = r["summary"]["meta"]
            cfg = r["cfg"]
            rows[f"{name}-s{s}"] = {
                "init_backbone_fp": m.get("init_backbone_fp"), "n_train_windows": m["n_train_windows"],
                "train_files": m.get("train_files", ["cache/pilot_v3/data/train3.u16 (v3 default)"]),
                "stream_tag": m.get("stream_tag", 3), "tokens_seen": r["summary"]["tokens_seen"],
                "train_flops_total": r["summary"]["train_flops_total"], "device": m["device"], "torch": m["torch"],
                "status": r["summary"]["status"], **{k: cfg.get(k) for k in keys}}
            ref.setdefault(s, rows[f"{name}-s{s}"]["init_backbone_fp"])
    ok = {}
    for k, v in rows.items():
        s = int(k.rsplit("-s", 1)[1])
        ok[k] = {"same_init_as_seed_group": v["init_backbone_fp"] == ref[s], "same_stream": v["stream_tag"] == 3 and
                 v["n_train_windows"] == 3337755, "same_hparams": all(v[x] == rows["A4-s0"][x] for x in
                                                                      ("lr", "batch_seqs", "warmup", "decay_frac", "wd", "clip", "compile")),
                 "completed": v["status"] == "COMPLETED"}
    return {"rows": rows, "checks": ok, "all_ok": all(all(c.values()) for c in ok.values())}


def main():
    comp = comparability()
    dump(comp, AN / "s23_comparability.json")
    res = {"note": "1B tokens, v3 protocol (train3, window order tag 3), seeds 0-2; dev4 = selection set; confirm3/cross3 = "
                   "historical re-check only. Single-seed configs (S128, S384) are exploratory.", "table": {}, "pairs": {}}
    W = {}
    for st in SETS:
        p = perdoc("A4", 0, st)
        if p is not None:
            W[st] = boot_weights(len(p[0]))
    for st in W:
        for name, seeds in {**REUSE, **NEW}.items():
            have = [s for s in seeds if perdoc(name, s, st) is not None]
            if not have:
                continue
            ps = [perdoc(name, s, st) for s in have]
            res["table"][f"{st}|{name}"] = {"per_seed": [nll(p) for p in ps], "mean": float(np.mean([nll(p) for p in ps])),
                                            "seeds": have}
        PAIRS = [("S256", "B256"), ("S256", "D256"), ("S256", "A4"), ("S256", "A3-FM"), ("D256", "B256"), ("S256", "A3"),
                 ("S256", "A2"), ("B256", "A4"), ("B256", "A3-FM"), ("D256", "A4"), ("D256", "A3-FM")]
        for x, y in PAIRS:
            xs = [perdoc(x, s, st) for s in (0, 1, 2)]
            ys = [perdoc(y, s, st) for s in (0, 1, 2)]
            if any(p is None for p in xs + ys):
                continue
            c = compare(xs, ys, W[st], labels=[x, y])
            if (x, y) == ("S256", "B256"):
                c["tost_0.5"] = tost(c, 0.005)
                c["tost_1.0"] = tost(c, 0.010)
            res["pairs"][f"{st}|{x} vs {y}"] = c
        for x in ("S128", "S384"):            # seed 0 (Stage 23 matrix) and, if run (R5), all seeds present for both
            for y in ("S256", "A4", "B256", "A2"):
                xs, ys = [perdoc(x, 0, st)], [perdoc(y, 0, st)]
                if any(p is None for p in xs + ys):
                    continue
                res["pairs"][f"{st}|{x} vs {y} (seed 0)"] = compare(xs, ys, W[st], labels=[x, y])
                both = [s for s in (0, 1, 2) if perdoc(x, s, st) is not None and perdoc(y, s, st) is not None]
                if len(both) >= 2:
                    res["pairs"][f"{st}|{x} vs {y} (seeds {','.join(map(str, both))})"] = compare(
                        [perdoc(x, s, st) for s in both], [perdoc(y, s, st) for s in both], W[st], labels=[x, y])
    dump(res, AN / "s23.json")
    sel = {"rule": "PLAN §5.3: relPPL(S256 vs B256) on dev4, 3-seed mean of final checkpoints, ≤ +0.5% ⇒ S256 primary; "
                   "else B256 primary. Both are trained in Stage 24 if the budget allows."}
    k = "dev4|S256 vs B256"
    if k in res["pairs"]:
        rp = res["pairs"][k]["rel_ppl"]
        sel.update({"rel_ppl_S256_vs_B256_dev4": rp, "primary": "S256" if rp <= 0.005 else "B256",
                    "secondary": "B256" if rp <= 0.005 else "S256",
                    "a3fm_steps": 57867 if rp <= 0.005 else 58172})
    dump(sel, AN / "s23_selection.json")
    for kk, v in res["table"].items():
        print(f"{kk:18s} {v['mean']:.4f}  per seed {['%.4f' % x for x in v['per_seed']]}")
    for kk, v in res["pairs"].items():
        print(f"{kk:34s} {100 * v['rel_ppl']:+.2f}% [{100 * v['rel_ppl_ci'][0]:+.2f}, {100 * v['rel_ppl_ci'][1]:+.2f}] "
              f"x better {v['n_x_better']}/{v['n_seeds']} seeds {['%+.4f' % d for d in v['per_seed_dnll']]}")
    print("selection", json.dumps(sel))
    print("comparability all_ok", comp["all_ok"])


if __name__ == "__main__":
    main()
