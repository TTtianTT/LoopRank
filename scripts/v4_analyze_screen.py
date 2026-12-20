"""Stage 22 analysis (CPU): 100M-token screening on dev4 (selection set) and dev3 (curves), seed 0, exploratory.

Inputs
  new v4 runs:     results/pilot_v4/screen/<name>/{summary.json, evals.jsonl, perdoc_dev3_final.npz}
  reused v3 runs:  results/pilot_v3/screen/<name>/...
  dev4 (post hoc): results/pilot_v4/screen_dev4/<name>/perdoc_dev4_final.npz (v4 runs)
                   results/pilot_v4/screen_dev4_v3/<name>/perdoc_dev4_final.npz (v3 runs)
Outputs: results/pilot_v4/analysis/screen.json, screen_table.csv
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looprank.pretrain.stats3 import boot_weights, dump, paired  # noqa: E402

RES3, RES4 = ROOT / "results" / "pilot_v3", ROOT / "results" / "pilot_v4"
AN = RES4 / "analysis"
REUSE = ["A2", "A3", "A4", "B16", "B32", "B64", "B128", "B256", "D64", "D1-64", "D2-64", "C64", "C64const", "C64scale",
         "C32", "C128"]
NEW = ["S16", "S32", "S64", "S128", "S192", "S256", "S320", "S384", "S448", "D256", "D2c-64", "D2c-256", "D1-256",
       "D2-256", "S256-first", "S256-interleave", "Bu256", "B256"]
LABEL = {"D2-64": "D2_legacy-64", "D2-256": "D2_legacy-256", "D2c-64": "D2_correct-64", "D2c-256": "D2_correct-256"}


def key(name, src):
    """unique key: the v4 rerun of B256 is 'B256(v4)'; everything else keeps its name."""
    return f"{name}(v4)" if (src == "v4" and name in REUSE) else name


def load_runs():
    runs = {}
    for src, names, res, dev4dir in (("v3", REUSE, RES3, "screen_dev4_v3"), ("v4", NEW, RES4, "screen_dev4")):
        for n in names:
            d = res / "screen" / f"{n}-s0"
            if not (d / "summary.json").exists():
                continue
            s = json.loads((d / "summary.json").read_text())
            if s["status"] != "COMPLETED":
                continue
            ev = [json.loads(l) for l in open(d / "evals.jsonl")]
            r = {"src": src, "name": n, "summary": s, "evals": ev, "arch": json.loads((d / "config.json").read_text())["arch"]}
            for st, p in (("dev3", d / "perdoc_dev3_final.npz"), ("dev4", RES4 / dev4dir / f"{n}-s0" / "perdoc_dev4_final.npz")):
                if p.exists():
                    z = np.load(p)
                    r[st] = (z["nll_doc"], z["ntok_doc"])
            runs[key(n, src)] = r
    return runs


def main():
    runs = load_runs()
    out = {"note": "Stage 22 screening, 100M tokens, seed 0, single run per config: exploratory only (PLAN §4.4).",
           "n_runs": len(runs), "table": {}, "pairs": {}, "rank_curves": {}, "curves_dev3": {}}
    W = {}
    for st in ("dev4", "dev3"):
        ref = runs.get("A4", {}).get(st)
        if ref is None:
            continue
        W[st] = boot_weights(len(ref[0]))
    for k, r in runs.items():
        row = {"src": r["src"], "arch": r["arch"], "tokens_per_s_train": r["summary"]["tokens_per_s_train"],
               "train_s": r["summary"]["train_s"], "train_flops_total": r["summary"]["train_flops_total"],
               "params": r["summary"]["params"]["total"], "peak_mem_gb": r["summary"]["peak_mem_gb"]}
        for st in ("dev4", "dev3"):
            if st in r and st in W:
                row[f"{st}_nll"] = float(r[st][0].sum() / r[st][1].sum())
                row[f"{st}_vs_A4"] = paired(runs["A4"][st][0], r[st][0], r[st][1], W[st])
        out["table"][k] = row
        out["curves_dev3"][k] = [(e["tokens"], e["dev3_nll"], e["tag"], e.get("train_s")) for e in r["evals"]]
    PAIRS = [("S256", "B256"), ("S256", "D256"), ("D256", "B256"), ("S256", "A4"), ("S256", "A3"), ("S256", "A2"),
             ("D2c-64", "B64"), ("D2c-64", "D2-64"), ("D1-64", "B64"), ("D2c-256", "B256"), ("D2-256", "B256"),
             ("D1-256", "B256"), ("D2c-256", "D2-256"), ("D2c-64", "A4"), ("D2c-256", "A4"),
             ("Bu256", "B256"), ("Bu256", "B256(v4)"), ("B256(v4)", "B256"), ("S256-first", "S256"), ("S256-interleave", "S256"),
             ("S128", "S256"), ("S384", "S256"), ("D64", "B64"), ("S64", "B64"), ("S64", "D64")]
    for st in W:
        for x, y in PAIRS:
            if x in runs and y in runs and st in runs[x] and st in runs[y]:
                out["pairs"][f"{st}|{x} vs {y}"] = paired(runs[y][st][0], runs[x][st][0], runs[x][st][1], W[st])
    for fam, pts in (("S", [("A2", 0)] + [(f"S{r}", r) for r in (16, 32, 64, 128, 192, 256, 320, 384, 448)] + [("A4", 512)]),
                     ("B", [("A2", 0)] + [(f"B{r}", r) for r in (16, 32, 64, 128, 256)] + [("A4", 512)]),
                     ("D", [(f"D{r}", r) for r in (64, 256)])):
        for st in W:
            out["rank_curves"][f"{st}|{fam}"] = [(r, out["table"][n][f"{st}_nll"], out["table"][n][f"{st}_vs_A4"]["rel_ppl"])
                                                 for n, r in pts if n in out["table"] and f"{st}_nll" in out["table"][n]]
    AN.mkdir(parents=True, exist_ok=True)
    dump(out, AN / "screen.json")
    with open(AN / "screen_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "label", "src", "dev4_nll", "dev4_relppl_vs_A4", "dev4_ci_lo", "dev4_ci_hi", "dev3_nll",
                    "dev3_relppl_vs_A4", "tokens_per_s_train", "params"])
        for k, row in sorted(out["table"].items(), key=lambda kv: kv[1].get("dev4_nll", 9)):
            v4 = row.get("dev4_vs_A4", {})
            w.writerow([k, LABEL.get(k, k), row["src"], f"{row.get('dev4_nll', float('nan')):.4f}",
                        f"{100 * v4.get('rel_ppl', float('nan')):.2f}",
                        f"{100 * v4['rel_ppl_ci'][0]:.2f}" if v4 else "", f"{100 * v4['rel_ppl_ci'][1]:.2f}" if v4 else "",
                        f"{row.get('dev3_nll', float('nan')):.4f}",
                        f"{100 * row.get('dev3_vs_A4', {}).get('rel_ppl', float('nan')):.2f}",
                        f"{row['tokens_per_s_train']:.0f}", row["params"]])
    for k, row in sorted(out["table"].items(), key=lambda kv: kv[1].get("dev4_nll", 9)):
        print(f"{LABEL.get(k, k):18s} dev4 {row.get('dev4_nll', float('nan')):.4f} "
              f"({100 * row.get('dev4_vs_A4', {}).get('rel_ppl', float('nan')):+.2f}%)  dev3 {row.get('dev3_nll', float('nan')):.4f} "
              f"({100 * row.get('dev3_vs_A4', {}).get('rel_ppl', float('nan')):+.2f}%)  {row['tokens_per_s_train']:.0f} tok/s")
    for k, v in out["pairs"].items():
        print(f"{k:32s} rel {100 * v['rel_ppl']:+.2f}% [{100 * v['rel_ppl_ci'][0]:+.2f}, {100 * v['rel_ppl_ci'][1]:+.2f}]")


if __name__ == "__main__":
    main()
