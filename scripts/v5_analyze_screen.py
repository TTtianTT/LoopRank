"""Stage 27-30 (step 1) analysis (CPU): 100M-token screening on dev5 (selection set), seed 0, single run per config.
EXPLORATORY ONLY (PILOT_V5_PLAN.md §3-§5, §8). Applies the pre-registered selection rules of PLAN §11.1 (rules 1, 3).

Inputs
  new v5 runs:   results/pilot_v5/screen/<name>-s0/{summary.json, evals.jsonl, config.json, perdoc_dev5_final.npz}
  reused runs:   results/pilot_v5/reuse_screen/<pv>-screen-<name>-s0/perdoc_dev5_final.npz (+ summary of the source run)
  checkpoints:   cache/pilot_v5/ckpt/screen/<name>-s0/final.pt (learned gate / injection vectors -> histograms)
Outputs: results/pilot_v5/analysis/screen.json, screen_table.csv
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from looprank.pretrain.stats3 import boot_weights, dump, paired  # noqa: E402
from v5_make_runs import SCREEN_27, SCREEN_28, SCREEN_29, SCREEN_LR, lr_tag  # noqa: E402

RES5 = ROOT / "results" / "pilot_v5"
RES = {"v3": ROOT / "results" / "pilot_v3", "v4": ROOT / "results" / "pilot_v4"}
CK5 = ROOT / "cache" / "pilot_v5" / "ckpt" / "screen"
AN = RES5 / "analysis"
REUSED = {"A4": "v3", "A3": "v3", "A2": "v3", "B256": "v3", "B64": "v3", "D64": "v3", "S256": "v4", "S256-first": "v4",
          "S256-interleave": "v4", "S128": "v4", "S192": "v4", "S320": "v4", "S384": "v4", "S64": "v4", "B256(v4)": "v4",
          "Bu256": "v4", "D256": "v4", "D1-256": "v4"}
SCALAR = ["R1-0.1", "R1-0.25", "R1-0.5", "R1-1.0", "R2", "R6r", "R6n"]
HIST = ["R7s2", "R7c2", "R7c1"]
SOFT = [n for n in SCREEN_28]
HE = ["HE-tok", "HE-tokd", "HE-sqrt", "HE-cal"]


def load():
    runs = {}
    for n in SCREEN_27 + SCREEN_28 + SCREEN_29 + [f"{a}{lr_tag(lr)}" for a, lr in SCREEN_LR]:
        d = RES5 / "screen" / f"{n}-s0"
        if not (d / "summary.json").exists():
            runs[n] = {"status": "MISSING"}
            continue
        s = json.loads((d / "summary.json").read_text())
        r = {"status": s["status"], "src": "v5", "summary": {k: s[k] for k in ("train_s", "tokens_per_s_train", "wall_s",
                                                                              "peak_mem_gb", "params", "flops")},
             "evals": [json.loads(l) for l in open(d / "evals.jsonl")]}
        p = d / "perdoc_dev5_final.npz"
        if p.exists():
            z = np.load(p)
            r["dev5"] = (z["nll_doc"], z["ntok_doc"])
        runs[n] = r
    for n, pv in REUSED.items():
        base = n.replace("(v4)", "")
        d = RES5 / "reuse_screen" / f"{pv}-screen-{base}-s0"
        p = d / "perdoc_dev5_final.npz"
        if not p.exists():
            runs[n] = {"status": "MISSING"}
            continue
        z = np.load(p)
        src = json.loads((RES[pv] / "screen" / f"{base}-s0" / "summary.json").read_text())
        runs[n] = {"status": src["status"], "src": pv, "dev5": (z["nll_doc"], z["ntok_doc"]),
                   "summary": {k: src.get(k) for k in ("train_s", "tokens_per_s_train", "wall_s", "peak_mem_gb", "params",
                                                       "flops")}}
    return runs


def iface_vectors(n):
    p = CK5 / f"{n}-s0" / "final.pt"
    if not p.exists():
        return None
    sd = torch.load(p, map_location="cpu", weights_only=False)["model"]
    out = {}
    for k, v in sd.items():
        if k in ("gate_a", "inj_a", "inj_c", "inj_da", "inj_alpha", "inj_B"):
            v = v.float()
            if k == "gate_a":
                v = torch.sigmoid(v)
                k = "g"
            out[k] = v.reshape(-1).tolist()
    return out


def hist_stats(v, edges=(0, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, 1.0)):
    v = np.asarray(v)
    h, _ = np.histogram(np.clip(v, 0, 1), bins=edges)
    ent = -(v * np.log2(np.clip(v, 1e-12, 1)) + (1 - v) * np.log2(np.clip(1 - v, 1e-12, 1)))
    return {"mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()), "max": float(v.max()),
            "frac_lt_0.1": float((v < 0.1).mean()), "frac_gt_0.9": float((v > 0.9).mean()),
            "entropy_bits_mean": float(ent.mean()), "hist_edges": list(edges), "hist_counts": h.tolist(),
            "frac_static_half_lt_0.5": float((v[:256] < 0.5).mean()) if len(v) == 512 else None,
            "frac_dynamic_half_gt_0.5": float((v[256:] > 0.5).mean()) if len(v) == 512 else None}


def main():
    runs = load()
    ok = {n: r for n, r in runs.items() if r.get("status") == "COMPLETED" and "dev5" in r}
    nt = next(iter(ok.values()))["dev5"][1]
    for r in ok.values():
        assert np.array_equal(r["dev5"][1], nt)
    W = boot_weights(len(nt))
    nll = {n: float(r["dev5"][0].sum() / nt.sum()) for n, r in ok.items()}
    out = {"note": "100M tokens, seed 0, one run per configuration: exploratory; dev5 is the selection set. Bootstrap CIs "
                   "cover document sampling only. S256-v5 is the v4 S256-s0 run repeated with the v5 code (same seed and data order): a "
                   "reproduction check of the code path, NOT a seed-noise estimate.",
           "status": {n: r["status"] for n, r in runs.items()}, "dev5_nll": nll, "vs_A4": {}, "vs_S256": {},
           "selection": {}, "lr": {}, "iface": {}, "throughput": {}}
    for ref, key in (("A4", "vs_A4"), ("S256", "vs_S256")):
        if ref not in ok:
            continue
        for n in ok:
            if n != ref:
                out[key][n] = paired(ok[ref]["dev5"][0], ok[n]["dev5"][0], nt, W)
    if "S256-v5" in ok and "S256" in ok:
        out["reproduction_S256_v5_code"] = out["vs_S256"]["S256-v5"]
    # ---- selection rules (PLAN §11.1, rules 1 and 3)
    def best(names):
        c = [n for n in names if n in nll]
        return min(c, key=lambda n: nll[n]) if c else None
    sel = out["selection"]
    sel["scalar_best"] = best(SCALAR)
    sel["history_best"] = best(HIST)
    sel["dense"] = "R5" if "R5" in nll else None
    sel["R6c_beats_R3_by_0.3pct"] = bool("R6c" in nll and "R3" in nll and np.expm1(nll["R6c"] - nll["R3"]) < -0.003)
    sel["to_1b_seed0_injection"] = [n for n in (sel["scalar_best"], sel["dense"], sel["history_best"]) if n] + \
        (["R6c"] if sel["R6c_beats_R3_by_0.3pct"] else [])
    sel["to_1b_seeds012"] = ["R3"]
    sel["soft_best"] = best(SOFT)
    sel["energy_best"] = best(HE)
    soft_1b = [sel["soft_best"]]
    for n in ("HA-lc", sel["energy_best"]):
        if n and n not in soft_1b:
            soft_1b.append(n)
    sel["to_1b_seed0_soft"] = [n for n in soft_1b if n]
    sel["rule_text"] = ("rule 1: best of {R1 x4, R2, R6r, R6n}, R5, best of {R7s2, R7c2, R7c1} -> 1B seed 0; R3 -> 1B "
                        "seeds 0-2; R6c if it beats R3 by > 0.3 %. rule 3: best of the 26 H runs + HA-lc + best of "
                        "{HE-tok, HE-tokd, HE-sqrt, HE-cal} -> 1B seed 0.")
    # ---- LR stability (step 1)
    for a, lr in SCREEN_LR:
        n = f"{a}{lr_tag(lr)}"
        st = runs.get(n, {}).get("status")
        e = {"status": st, "diverged": st == "DIVERGED"}
        if n in ok and a in ok:
            e["vs_lr1e-3"] = paired(ok[a]["dev5"][0], ok[n]["dev5"][0], nt, W)
        out["lr"][n] = e
    out["lr_rule"] = {a: ("1.25e-3 at 1B (diverged at 1.5e-3 in 100M)" if out["lr"].get(f"{a}-lr0.0015", {}).get("diverged")
                          else "1.5e-3 at 1B") for a in ("A4", "S256", "R3", "A3")}
    # ---- learned interface vectors
    for n in ("R3", "R6c", "R7c2", "R7c1", "R2", "R6r", "R6n", "R7s2", "HA-lc", "HR-lc", "HA-ls", "HR-ls", "HA-ls95"):
        v = iface_vectors(n)
        if v is None:
            continue
        e = {}
        for k, vec in v.items():
            if len(vec) == 1:
                e[k] = vec[0]
            elif k == "g":
                e[k] = hist_stats(vec)
            else:
                arr = np.asarray(vec)
                e[k] = {"mean": float(arr.mean()), "std": float(arr.std()), "min": float(arr.min()), "max": float(arr.max()),
                        "q05_q50_q95": np.quantile(arr, [.05, .5, .95]).tolist()}
                if k in ("inj_a", "inj_c") and len(arr) == 512:
                    e[k]["first_half_mean"] = float(arr[:256].mean())
                    e[k]["second_half_mean"] = float(arr[256:].mean())
        out["iface"][n] = e
    for n, r in runs.items():
        if r.get("status") == "COMPLETED" and r.get("summary"):
            out["throughput"][n] = r["summary"].get("tokens_per_s_train")
    AN.mkdir(parents=True, exist_ok=True)
    dump(out, AN / "screen.json")
    with open(AN / "screen_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "status", "dev5_nll", "relppl_vs_A4", "ci_lo", "ci_hi", "relppl_vs_S256", "ci_lo", "ci_hi",
                    "params", "tokens_per_s_train"])
        for n in sorted(runs, key=lambda q: nll.get(q, 99)):
            a = out["vs_A4"].get(n, {})
            s = out["vs_S256"].get(n, {})
            pr = (runs[n].get("summary") or {}).get("params") or {}
            w.writerow([n, runs[n].get("status"), nll.get(n), a.get("rel_ppl"), *(a.get("rel_ppl_ci") or [None, None]),
                        s.get("rel_ppl"), *(s.get("rel_ppl_ci") or [None, None]), pr.get("total"),
                        out["throughput"].get(n)])
    print(json.dumps(out["selection"], indent=1))
    print(json.dumps(out["lr_rule"], indent=1))
    for n in sorted(nll, key=nll.get):
        print(f"{n:16s} {nll[n]:.4f}  vsA4 {out['vs_A4'].get(n, {}).get('rel_ppl', 0) * 100:+.2f}%  "
              f"vsS256 {out['vs_S256'].get(n, {}).get('rel_ppl', 0) * 100:+.2f}%")


if __name__ == "__main__":
    main()
