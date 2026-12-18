"""Build and freeze configs/pilot_v1_confirm.json from DEVELOPMENT results only (CPU).

Selection rules (written here before any confirmation run):
  * best functional basis  = the S4 gradient/Fisher basis with the lowest mean dev ΔNLL over ranks {64, 128, 256}
  * best learned projector = for each rank, the learned file with the lowest dev ΔNLL (P0 and extended families)
  * best method per rank   = lowest dev ΔNLL among {cpca, dpca, best functional, best learned} (used by decisions A/B)
  scripts/slurm/submit.sh --cpu --name freeze --time 00:10:00 -- scripts/make_freeze.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank.common import CACHE, DATA, MANIFESTS, RES, ROOT, git_commit, sha256_file  # noqa: E402
from looprank.freeze import write_frozen  # noqa: E402
from looprank.model_io import MODEL_REVISIONS  # noqa: E402
from looprank.stats import B_DEFAULT, D_MIN  # noqa: E402

RANKS = [32, 64, 128, 256, 512]
FUNC = {"bn_gclean": "gclean12", "bn_gmid": "gmid12", "bn_gstart": "gstart12", "bn_gmulti": "gmulti12",
        "bn_fisher": "fisher12", "bn_ngclean": "ngclean12", "bn_ngmid": "ngmid12", "bn_nfisher": "nfisher12"}


def main():
    s = pd.read_csv(RES / "explore" / "sweep_wt_dev" / "summary.csv")
    s4 = s[(s.family == "S4")]

    def dev(method, r):
        q = s4[(s4.method == method) & (s4["rank"] == r) & (s4.seed.isna() | (s4.seed == 0))]
        return float(q.dnll.iloc[0]) if len(q) else float("inf")

    fscore = {m: sum(dev(m, r) for r in (64, 128, 256)) / 3 for m in FUNC}
    best_func = min(fscore, key=fscore.get)
    learned_rows = s4[s4.method.str.startswith("learned_")]
    learned_by_rank = {}
    for _, row in learned_rows.iterrows():
        r = int(row.method.split("_r")[1].split("_")[0])
        if int(row["rank"]) != r:
            continue
        if r not in learned_by_rank or row.dnll < learned_by_rank[r][1]:
            learned_by_rank[r] = (row.method, float(row.dnll))
    learned_files = sorted({f"{m}.pt" for m in learned_rows.method.unique()})
    best_per_rank = {}
    for r in RANKS:
        cand = {"cpca": dev("bn_cpca", r), "dpca": dev("bn_dpca", r), best_func: dev(best_func, r)}
        if r in learned_by_rank:
            cand[learned_by_rank[r][0]] = learned_by_rank[r][1]
        best_per_rank[r] = min(cand, key=cand.get)

    lm = [{"name": "BASE|full", "kind": "full"}, {"name": "BASE|static", "kind": "static"},
          {"name": "BASE|readout1", "kind": "readout", "t": 1}, {"name": "BASE|readout3", "kind": "readout", "t": 3}]
    for r in (1024,):   # full-curve endpoint + makes decision E testable (single-boundary relPPL <= 2% only at high rank on dev)
        lm.append({"name": f"S4|bn_cpca|b12|r{r}", "kind": "bottleneck", "basis": "pca", "key": "cpool23", "rank": r})
        lm.append({"name": f"S4|bn_dpca|b12|r{r}", "kind": "bottleneck", "basis": "pca", "key": "dpool12", "rank": r})
        lm.append({"name": f"S4|{best_func}|b12|r{r}", "kind": "bottleneck", "basis": "grad", "key": FUNC[best_func], "rank": r})
        for pos, bnds in (("b1", [1]), ("b2", [2]), ("b12", [1, 2])):
            lm.append({"name": f"S2|dpca|{pos}|r{r}", "kind": "proj", "basis": "pca", "key": "d{k}", "boundaries": bnds, "rank": r})
    for r in RANKS:
        for sd in range(5):
            lm.append({"name": f"S4|bn_rand|b12|r{r}|s{sd}", "kind": "bottleneck", "basis": "random", "seed": sd, "rank": r})
        lm.append({"name": f"S4|bn_cpca|b12|r{r}", "kind": "bottleneck", "basis": "pca", "key": "cpool23", "rank": r})
        lm.append({"name": f"S4|bn_dpca|b12|r{r}", "kind": "bottleneck", "basis": "pca", "key": "dpool12", "rank": r})
        lm.append({"name": f"S4|{best_func}|b12|r{r}", "kind": "bottleneck", "basis": "grad", "key": FUNC[best_func], "rank": r})
        lm.append({"name": f"S4|shuffle|b12|r{r}", "kind": "bn_shuffle", "key": "cpool23", "rank": r})
        for pos, bnds in (("b1", [1]), ("b2", [2]), ("b3", [3]), ("b12", [1, 2]), ("b123", [1, 2, 3])):
            lm.append({"name": f"S2|dpca|{pos}|r{r}", "kind": "proj", "basis": "pca", "key": "d{k}", "boundaries": bnds, "rank": r})
            lm.append({"name": f"S2|rand|{pos}|r{r}|s0", "kind": "proj", "basis": "random", "seed": 0, "boundaries": bnds, "rank": r})
        lm.append({"name": f"S2|scal_fix|b12|r{r}", "kind": "scal_fix", "key": "d{k}", "boundaries": [1, 2], "rank": r})
    for r in (64, 128, 256):
        lm.append({"name": f"S4|bn_cpca_ls|b12|r{r}", "kind": "bottleneck", "basis": "pca_ls", "keys": {"1": "c2", "2": "c3"}, "rank": r})
        for m in FUNC:
            if m != best_func and m in ("bn_gclean", "bn_gmid", "bn_ngclean", "bn_nfisher", "bn_fisher"):
                lm.append({"name": f"S4|{m}|b12|r{r}", "kind": "bottleneck", "basis": "grad", "key": FUNC[m], "rank": r})
    for r in (128, 512):
        lm.append({"name": f"S4|noanchor|b12|r{r}", "kind": "noanchor", "key": "hpool23", "rank": r})
    for f in learned_files:
        m = f[:-3]
        r = int(m.split("_r")[1].split("_")[0])
        lm.append({"name": f"S4|{m}|b12|r{r}", "kind": "bottleneck", "basis": "learned", "file": f, "rank": r})
    for pos, bnds in (("b1", [1]), ("b12", [1, 2]), ("b123", [1, 2, 3])):
        lm.append({"name": f"S2|zero|{pos}|r0", "kind": "zero", "boundaries": bnds})

    mc = [{"name": "BASE|full", "kind": "full"}, {"name": "BASE|static", "kind": "static"},
          {"name": "S4|bn_rand|b12|r128|s0", "kind": "bottleneck", "basis": "random", "seed": 0, "rank": 128}]
    for r in (64, 128, 256):
        mc.append({"name": f"S4|bn_cpca|b12|r{r}", "kind": "bottleneck", "basis": "pca", "key": "cpool23", "rank": r})
        mc.append({"name": f"S4|{best_func}|b12|r{r}", "kind": "bottleneck", "basis": "grad", "key": FUNC[best_func], "rank": r})
    for r, (m, _) in sorted(learned_by_rank.items()):
        mc.append({"name": f"S4|{m}|b12|r{r}", "kind": "bottleneck", "basis": "learned", "file": f"{m}.pt", "rank": r})
    mc.append({"name": "S4|bn_cpca|b12|r512", "kind": "bottleneck", "basis": "pca", "key": "cpool23", "rank": 512})

    inputs = ["manifests/data_manifest.json", "data/processed/wt_confirm.npz", "data/processed/c4_confirm.npz",
              "data/processed/mc_hellaswag.jsonl.gz", "data/processed/mc_piqa.jsonl.gz", "data/processed/mc_arc_easy.jsonl.gz",
              "cache/pilot_v1/moments/wt_calib.pt", "cache/pilot_v1/moments/grads_wt_calib.pt"] + \
             [f"cache/pilot_v1/bases/{f}" for f in learned_files]
    cfg = {
        "pilot": "LoopRank Pilot v1", "plan": "PILOT_V1_PLAN.md",
        "model": {"id": "ByteDance/Ouro-1.4B", "revision": MODEL_REVISIONS["ByteDance/Ouro-1.4B"], "dtype": "bfloat16",
                  "attn": "sdpa", "use_cache": False, "exit_at_step": 3, "use_weighted_exit": False},
        "pad_id": 0, "lm_sets": ["wt_confirm", "c4_confirm"],
        "mc_tasks": {"hellaswag": {"n_items": None}, "piqa": {"n_items": None}, "arc_easy": {"n_items": None}},
        "mc_scoring": {"primary": "acc_norm (char-length normalised)", "secondary": "acc", "bos_prefix": True},
        "confirm_ranks": RANKS, "random_seeds": [0, 1, 2, 3, 4], "bootstrap": {"B": B_DEFAULT, "seed": 20261219, "unit": "document / item"},
        "primary_metric": "token-weighted ΔNLL (nats/token) of the true dynamic bottleneck (b1,b2; final loop full) vs full",
        "decision": {"D_min_nats": D_MIN, "strong_go": {"rank_max": 128, "rel_ppl_max": 0.02, "R_min": 0.90, "mc_drop_pp_max": 1.0},
                     "go": {"rank_max": 256, "rel_ppl_max": 0.05, "R_min": 0.80, "mc_drop_pp_max": 2.0},
                     "functional": {"rel_reduction_min": 0.20, "ci_excludes_zero": True},
                     "shared": {"abs_nats": 0.01, "rel": 0.10}, "accumulated": {"ratio_min": 1.5, "single_rel_ppl_max": 0.02},
                     "weak": {"rank": 512, "rel_ppl_gt": 0.05, "R_lt": 0.80}},
        "dev_selection": {"best_functional": best_func, "functional_dev_mean_dnll_64_128_256": fscore,
                          "learned_by_rank": {str(k): v for k, v in learned_by_rank.items()},
                          "best_method_per_rank": {str(k): v for k, v in best_per_rank.items()}},
        "learned_files": learned_files, "lm_policies": lm, "mc_policies": mc,
        "input_sha256": {p: sha256_file(ROOT / p) for p in inputs},
        "code_commit_at_build": git_commit()["commit"],
    }
    out = write_frozen(cfg, ROOT / "configs" / "pilot_v1_confirm.json")
    print(json.dumps({k: out[k] for k in ("dev_selection", "freeze")}, indent=1))
    print(len(lm), "LM policies,", len(mc), "MC policies")


if __name__ == "__main__":
    main()
