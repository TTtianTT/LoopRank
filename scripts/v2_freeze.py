"""Write the FROZEN Pilot v2 confirmation configuration (configs/pilot_v2_confirm.json + .sha256). CPU only.

  scripts/slurm/submit_v2.sh --cpu --name freeze --time 00:10:00 -- scripts/v2_freeze.py

Selections are read from the dev2 analyses (results/pilot_v2/explore/analysis/{stage10,stage11}.json, arms.csv)
and follow PILOT_V2_PLAN.md §7/§8/§10 and §13 A2 (all by dev2 only):
  * T*: the M1 r128 arm among T1–T3 (both LR arms) with the lowest dev2 ΔNLL; the pre-registered-LR T* is also kept;
  * M2: the better of M2g / M2d on dev2 per rank;
  * every Stage-11 family that has 3 seeds at r128 / r64 is confirmed (B and C are decided on confirm2);
  * extra variants (gates, M4–M6, warm-start) are included only if listed in --extra (dev2-selected).
Every input file (data, manifest, v1 bases and moments, v2 checkpoints) is pinned by sha256.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank.common import CACHE, CACHE2, DATA, RES2, ROOT, sha256_file  # noqa: E402
from looprank.freeze import rel, write_frozen  # noqa: E402
from looprank.model_io import MODEL_REVISIONS  # noqa: E402

AN = RES2 / "explore" / "analysis"
V1_REFS = {32: "learned_r32_cpca_x.pt", 64: "learned_r64_cpca_big.pt", 128: "learned_r128_cpca_big.pt"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", default="", help="comma-separated arm names (dev2-selected extra variants)")
    ap.add_argument("--mc-arms", default="", help="comma-separated arm names scored on the downstream tasks")
    ap.add_argument("--ouro26", default="", help="comma-separated Ouro-2.6B run names (P1 replication, §10.4)")
    a = ap.parse_args()
    arms = pd.read_csv(AN / "arms.csv")
    runs = pd.read_csv(AN / "runs.csv")
    st10 = json.loads((AN / "stage10.json").read_text())["stage10"]
    sel = {"T_star_r128_any": st10["r128"]["any_arm"]["T_star"], "T_star_r128_prereg": st10["r128"]["prereg"]["T_star"]}
    if "r32" in st10 and "any_arm" in st10["r32"]:
        sel["T_star_r32_any"] = st10["r32"]["any_arm"]["T_star"]
    confirm_arms = {st10["r128"]["T0"], sel["T_star_r128_any"], sel["T_star_r128_prereg"]}
    if "r32" in st10:
        confirm_arms.add(st10["r32"]["T0"])
        if "T_star_r32_any" in sel:
            confirm_arms.add(sel["T_star_r32_any"])
    for r in (32, 64, 128):
        fam = arms[(arms.r == r) & (arms.budget == "T2") & (arms.tag.fillna("") == "")]
        for f in ("M1", "M2g", "M2d", "M3a", "M3"):
            x = fam[fam.family == f]
            if len(x):
                confirm_arms.add(x.arm.iloc[0])
        m2 = fam[fam.family.isin(["M2g", "M2d"])].sort_values("dnll")
        if len(m2):
            sel[f"M2_best_r{r}"] = m2.arm.iloc[0]
        t3 = arms[(arms.r == r) & (arms.budget == "T3") & (arms.tag.fillna("") == "")]
        confirm_arms |= set(t3.arm)
    confirm_arms |= {x for x in a.extra.split(",") if x}
    lm_pol = [{"name": "BASE|full4", "kind": "full", "t": 4}, {"name": "BASE|full3", "kind": "full", "t": 3},
              {"name": "BASE|full2", "kind": "full", "t": 2}, {"name": "BASE|static", "kind": "static"}]
    lm_pol += [{"name": f"PCA|r{r}", "kind": "pca", "key": "cpool23", "rank": r} for r in (32, 64, 128)]
    lm_pol += [{"name": f"V1|r{r}", "kind": "v1", "file": V1_REFS[r]} for r in (32, 64, 128)]
    ifaces = {}
    for arm in sorted(confirm_arms):
        for rr in runs[runs.arm == arm].itertuples():
            ck = CACHE2 / "ifaces" / f"{rr.run}.pt"
            ifaces[rr.run] = {"file": rel(ck), "which": "best_kl", "arm": arm, "seed": int(rr.seed)}
            lm_pol.append({"name": f"IF|{rr.run}", "kind": "iface", "iface": rr.run})
    mc_arms = [x for x in a.mc_arms.split(",") if x] or [sel["T_star_r128_any"], "M3-r128-T2", st10["r128"]["T0"]]
    mc_pol = [p for p in lm_pol if p["name"] in ("BASE|full4", "BASE|full3", "BASE|full2", "PCA|r128", "V1|r128")]
    for arm in mc_arms:
        mc_pol += [p for p in lm_pol if p["kind"] == "iface" and ifaces[p["iface"]]["arm"] == arm]
    lm_sets = {"confirm2": "main (WikiText-103 train articles never used in v1)", "cross2": "cross-corpus (C4, unused by v1)",
               "wt_confirm": "historical v1 confirmation (replication only)", "c4_confirm": "historical v1 confirmation (replication only)"}
    mc_tasks = {f"mc2_{t}": {"file": f"data/processed/mc2_{t}.jsonl.gz", "role": "fresh downstream (unused splits)"}
                for t in ("hellaswag", "piqa", "arc_easy")}
    files = [DATA / f"{s}.npz" for s in lm_sets] + [ROOT / m["file"] for m in mc_tasks.values()]
    files += [ROOT / "manifests" / "data_manifest_v2.json", CACHE / "moments" / "wt_calib.pt"]
    files += [CACHE / "bases" / f for f in V1_REFS.values()] + [ROOT / s["file"] for s in ifaces.values()]
    o26 = None
    if a.ouro26:
        o_runs = [x for x in a.ouro26.split(",") if x]
        recs = {n: json.loads((RES2 / "explore" / "train" / f"{n}.json").read_text()) for n in o_runs}
        fps = {r["backbone_fingerprint"] for r in recs.values()}
        assert len(fps) == 1 and all(r["model"] == "ByteDance/Ouro-2.6B" and r["frozen_backbone_ok"] for r in recs.values())
        o_if = {n: {"file": rel(CACHE2 / "ifaces" / f"{n}.pt"), "which": "best_kl", "seed": 0} for n in o_runs}
        o26 = {"model": {"id": "ByteDance/Ouro-2.6B", "revision": MODEL_REVISIONS["ByteDance/Ouro-2.6B"],
                         "param_fingerprint": fps.pop()},
               "calib": "ouro26_wt_calib", "lm_sets": ["confirm2", "cross2"], "ifaces": o_if,
               "lm_policies": lm_pol[:4] + [{"name": "PCA|r128", "kind": "pca", "key": "cpool23", "rank": 128}]
               + [{"name": f"IF|{n}", "kind": "iface", "iface": n} for n in o_runs]}
        files += [CACHE / "moments" / "ouro26_wt_calib.pt"] + [ROOT / v["file"] for v in o_if.values()]
    smoke = json.loads((RES2 / "smoke" / "smoke.json").read_text())
    cfg = {
        "pilot": "v2",
        "model": {"id": "ByteDance/Ouro-1.4B", "revision": MODEL_REVISIONS["ByteDance/Ouro-1.4B"],
                  "param_fingerprint": smoke["fingerprint"]},
        "pad_id": 0, "lm_sets": lm_sets, "mc_tasks": mc_tasks, "lm_policies": lm_pol, "mc_policies": mc_pol,
        "ifaces": ifaces, "v1_files": {f: rel(CACHE / "bases" / f) for f in V1_REFS.values()},
        "input_sha256": {rel(f): sha256_file(f) for f in files},
        "ouro26": o26,
        "selection": sel, "confirm_arms": sorted(confirm_arms), "mc_arms": mc_arms,
        "analysis": {"bootstrap": 2000, "unit": "document (LM) / item (MC)", "primary_checkpoint": "best_kl (es2)",
                     "near_dup_sensitivity_confirm2": "exclude sequences with >=50% 13-gram overlap with train2 (A6)"},
        "decision_rules": "PILOT_V2_PLAN.md §11 (+ §13 A2, A5, A6)",
    }
    out = ROOT / "configs" / "pilot_v2_confirm.json"
    if out.exists():
        raise SystemExit(f"{out} exists: freezing happens once")
    c = write_frozen(cfg, out)
    print(json.dumps({"selection": sel, "n_lm_policies": len(lm_pol), "n_mc_policies": len(mc_pol),
                      "config_sha256": c["freeze"]["config_sha256"]}, indent=1))


if __name__ == "__main__":
    main()
