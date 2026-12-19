"""Pilot v2 HellaSwag anomaly diagnostics analysis (CPU; v1 historical validation items only).

  scripts/slurm/submit_v2.sh --cpu --name an-hs --time 00:15:00 -- scripts/v2_analyze_hs.py

Reads results/pilot_v2/hs_diag/{rows.parquet, audit.json, lmeval_check.json}; writes hs_analysis.json + tables.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank import stats as ST  # noqa: E402
from looprank.common import RES2, write_json  # noqa: E402

D = RES2 / "hs_diag"


def item_table(df, pol):
    """Per item: acc / acc_norm correctness, predictions, margins (acc_norm scale), chosen length."""
    ll = df[f"ll|{pol}"].values
    nrm = ll / df.char_len.clip(lower=1).values
    out = []
    for i, g in df.assign(ll=ll, nrm=nrm).groupby("item", sort=True):
        g = g.sort_values("choice")
        gold = int(g.gold.iloc[0])
        pa, pn = int(g.ll.values.argmax()), int(g.nrm.values.argmax())
        others = np.delete(g.nrm.values, gold)
        out.append({"item": i, "gold": gold, "acc": float(pa == gold), "acc_norm": float(pn == gold), "pred_norm": pn,
                    "margin_norm": float(g.nrm.values[gold] - others.max()),
                    "picked_longest_norm": float(pn == int(g.char_len.values.argmax())),
                    "gold_char_len": int(g.char_len.values[gold]), "ctx_len": int(g.ctx_len.iloc[0])})
    return pd.DataFrame(out).set_index("item")


def main():
    df = pd.read_parquet(D / "rows.parquet")
    pols = [c[3:] for c in df.columns if c.startswith("ll|")]
    T = {p: item_table(df, p) for p in pols}
    n = len(T["full4"])
    W = ST.boot_weights(n)
    res = {"n_items": n, "policies": {}}
    for p in pols:
        t = T[p]
        r = {"acc": 100 * t.acc.mean(), "acc_norm": 100 * t.acc_norm.mean(),
             "drop_vs_full4": ST.acc_paired(T["full4"].acc_norm.values, t.acc_norm.values, W=W),
             "drop_vs_full2": ST.acc_paired(T["full2"].acc_norm.values, t.acc_norm.values, W=W),
             "mean_margin_norm": float(t.margin_norm.mean()), "picked_longest_norm": 100 * t.picked_longest_norm.mean(),
             "flips_vs_full4": {"correct_to_wrong": int(((T["full4"].acc_norm == 1) & (t.acc_norm == 0)).sum()),
                                "wrong_to_correct": int(((T["full4"].acc_norm == 0) & (t.acc_norm == 1)).sum())}}
        # where the log-likelihood change sits: first continuation token vs the rest (gold choices)
        gsel = df.choice == df.gold
        dtot = (df.loc[gsel, f"ll|{p}"] - df.loc[gsel, "ll|full4"]).mean()
        dfirst = (df.loc[gsel, f"ll1|{p}"] - df.loc[gsel, "ll1|full4"]).mean()
        r["gold_dll_total"], r["gold_dll_first_token"] = float(dtot), float(dfirst)
        # same for the mean over wrong choices: does compression hurt gold more than distractors?
        wsel = ~gsel
        r["wrong_dll_total"] = float((df.loc[wsel, f"ll|{p}"] - df.loc[wsel, "ll|full4"]).mean())
        res["policies"][p] = r
    # length buckets (gold continuation length quartiles, context length quartiles), acc_norm
    q = T["full4"]
    gq = pd.qcut(q.gold_char_len, 4, labels=False, duplicates="drop")
    cq = pd.qcut(q.ctx_len, 4, labels=False, duplicates="drop")
    buckets = {}
    for p in ("full4", "full2", "bn|pca_r128", "bn|v1_r128_big", "bn|rand_r128_s0", "ctxonly|pca_r128", "scoredonly|pca_r128"):
        if p not in T:
            continue
        buckets[p] = {"gold_len_q": T[p].acc_norm.groupby(gq).mean().mul(100).round(2).tolist(),
                      "ctx_len_q": T[p].acc_norm.groupby(cq).mean().mul(100).round(2).tolist()}
    res["length_buckets_acc_norm"] = buckets
    res["bucket_edges"] = {"gold_char_len": q.gold_char_len.quantile([0, .25, .5, .75, 1]).tolist(),
                           "ctx_tokens": q.ctx_len.quantile([0, .25, .5, .75, 1]).tolist()}
    # correlation of the PCA damage with distractor-vs-gold length difference
    pca = T.get("bn|pca_r128")
    if pca is not None:
        flip = (q.acc_norm == 1) & (pca.acc_norm == 0)
        res["pca_r128_flip_rate_by_gold_len_q"] = flip.groupby(gq).mean().mul(100).round(2).tolist()
    for f in ("audit.json", "lmeval_check.json", "lmeval_setup.json"):
        if (D / f).exists():
            res[f.replace(".json", "")] = json.loads((D / f).read_text())
    write_json(D / "hs_analysis.json", res)
    tab = pd.DataFrame({p: {"acc": r["acc"], "acc_norm": r["acc_norm"], "drop_pp": r["drop_vs_full4"]["diff_pp"],
                            "drop_lo": r["drop_vs_full4"]["lo"], "drop_hi": r["drop_vs_full4"]["hi"],
                            "vs_full2_pp": r["drop_vs_full2"]["diff_pp"], "margin": r["mean_margin_norm"],
                            "longest%": r["picked_longest_norm"], "gold_dll": r["gold_dll_total"],
                            "gold_dll_first": r["gold_dll_first_token"], "wrong_dll": r["wrong_dll_total"]}
                        for p, r in res["policies"].items()}).T
    tab.to_csv(D / "hs_policies.csv")
    print(tab.round(3).to_string())
    print(json.dumps({k: res[k] for k in ("length_buckets_acc_norm", "bucket_edges")}, indent=1))


if __name__ == "__main__":
    main()
