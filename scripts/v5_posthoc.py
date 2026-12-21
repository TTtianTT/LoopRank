"""Pilot v5 post-hoc comparisons on confirm5 / cross5 (CPU; EXPLORATORY — chosen after the confirmation results were
seen, no decision rule uses them, no multiplicity correction). Reads the frozen evaluations written by
scripts/v5_eval.py --freeze configs/pilot_v5/confirm.json (results/pilot_v5/confirm{,1b}/).

Questions: does a zero-parameter scalar anchor (R1-0.25: x' = y + 0.25 b) or an energy-matched soft update reach S256
at 1B; how large is S256's own LR effect on confirm5; single-seed context for R6c.

Output: results/pilot_v5/analysis/posthoc.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looprank.pretrain.stats5 import boot_weights, compare_p, dump, perdoc  # noqa: E402

RES5 = ROOT / "results" / "pilot_v5"
PAIRS_1B_SEED0 = [("R1-0.25", "S256"), ("R1-0.25", "A4"), ("HE-tok", "A4"), ("R6c", "S256"), ("R6c", "R3"),
                  ("S256-lr0.0015", "S256"), ("A3-lr0.0015", "A3"), ("HA-lc", "R7c2"), ("R7c2", "R5")]
PAIRS_1B_3SEEDS = [("HA-lc", "R7c2"), ("R7c2", "R5"), ("R7c2", "A3-FM"), ("B256", "R7c2"), ("HA-lc", "A4")]


def main():
    fz = json.loads((ROOT / "configs" / "pilot_v5" / "confirm.json").read_text())
    models = {m["name"]: m for m in fz["models"]}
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
    out = {"label": "EXPLORATORY post-hoc (after confirmation results were seen); no multiplicity correction",
           "comparisons": {}}
    for x, y in PAIRS_1B_SEED0:
        out["comparisons"][f"{x} vs {y} (1B, seed 0)"] = {st: cmp(x, y, [0], st) for st in ("confirm5", "cross5")}
    for x, y in PAIRS_1B_3SEEDS:
        out["comparisons"][f"{x} vs {y} (1B, seeds 0-2)"] = {st: cmp(x, y, [0, 1, 2], st) for st in ("confirm5", "cross5")}
    dump(out, RES5 / "analysis" / "posthoc.json")
    for k, c in out["comparisons"].items():
        a, b = c["confirm5"], c["cross5"]
        print(f"{k:40s} confirm5 {a['rel_ppl'] * 100:+.2f}% [{a['rel_ppl_ci'][0] * 100:+.2f}, {a['rel_ppl_ci'][1] * 100:+.2f}] "
              f"seeds {[round(v * 100, 2) for v in a['per_seed_rel_ppl']]}  cross5 {b['rel_ppl'] * 100:+.2f}% "
              f"[{b['rel_ppl_ci'][0] * 100:+.2f}, {b['rel_ppl_ci'][1] * 100:+.2f}]")


if __name__ == "__main__":
    main()
