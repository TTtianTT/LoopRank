"""Pilot v2 Stage 9 trajectory diagnostics analysis (CPU; dev2, mechanism only).

  scripts/slurm/submit_v2.sh --cpu --name an-traj --time 00:10:00 -- scripts/v2_analyze_traj.py

Per condition: mean per-token deviation from the natural trajectory after each loop (post-norm state h and pre-norm
residual p), relative errors, cosines; error gains across loops; ΔNLL / KL; closed-loop vs teacher-forced (inject2)
b1+b2. Boundary k=1 acts on the loop-2 output (state entering loop 3), k=2 on the loop-3 output.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank.common import RES2, write_json  # noqa: E402
from looprank.v2an import Sweep  # noqa: E402

D = RES2 / "explore" / "traj_dev2_traj"


def main():
    T = pd.read_parquet(D / "traj_sums.parquet")
    pdoc = pd.read_parquet(D / "per_doc.parquet")
    # per_doc has no BASE|full4 row: ΔNLL is relative to the natural trajectory, i.e. KL-matched reference; use the
    # dev2 Stage-7 sweep's full4 for ΔNLL (same documents, same B200, same batching)
    s78 = pd.read_parquet(RES2 / "explore" / "sweep_dev2_s78" / "per_doc.parquet")
    S = Sweep([pdoc, s78[s78.cfg == "BASE|full4"]])
    nat = T.loc["NAT"]
    n = nat["n_real"]
    out = {"natural": {k: float(nat[k] / n) for k in nat.index if k != "n_real"}, "conditions": {}}
    for c in T.index:
        if c == "NAT":
            continue
        r = T.loc[c]
        m = {k: float(r[k] / r["n_real"]) for k in r.index if k != "n_real" and pd.notna(r[k])}
        rec = {"mean": m}
        e2, e3o, e3, e4 = (m.get(k) for k in ("post_t2_err", "out_t3_err", "post_t3_err", "out_t4_err"))
        if e2 and e3o:
            rec["gain_loop3"] = e3o / e2                  # error carried through loop 3 / error injected at b1
        if e3 and e4:
            rec["gain_loop4"] = e4 / e3                   # error after loop 4 / state error entering loop 4
        if e2 and e4 and "|b1|" in c:
            rec["gain_b1_to_final"] = e4 / e2
        if S.has(c):
            d = S.diff(c, "BASE|full4")
            rec["dnll"], rec["dnll_lo"], rec["dnll_hi"] = d["diff"], d["lo"], d["hi"]
            rec["kl"] = S.mean(c, "kl")
        out["conditions"][c] = rec
    # closed vs teacher-forced second injection
    cmp = {}
    for c in out["conditions"]:
        if c.endswith("|b12|closed"):
            j = c.replace("|closed", "|inject2")
            if S.has(c) and S.has(j):
                cmp[c.split("|")[1]] = {"closed_minus_inject2": S.diff(c, j),
                                        "closed": out["conditions"][c].get("dnll"), "inject2": out["conditions"][j].get("dnll")}
    out["closed_vs_inject2"] = cmp
    write_json(RES2 / "explore" / "analysis" / "traj.json", out)
    rows = []
    for c, rec in out["conditions"].items():
        m = rec["mean"]
        rows.append({"cond": c, "dnll": rec.get("dnll"), "kl": rec.get("kl"), "e_post2": m.get("post_t2_err"),
                     "e_out3": m.get("out_t3_err"), "e_post3": m.get("post_t3_err"), "e_out4": m.get("out_t4_err"),
                     "rel_out4": m.get("out_t4_rel"), "cos_out4": m.get("out_t4_cos"), "pre_out4": m.get("pre_t4_err"),
                     "gain3": rec.get("gain_loop3"), "gain4": rec.get("gain_loop4"), "gain_b1_final": rec.get("gain_b1_to_final")})
    tab = pd.DataFrame(rows)
    tab.to_csv(RES2 / "explore" / "analysis" / "traj_table.csv", index=False)
    pd.set_option("display.width", 250)
    print(tab.round(4).to_string())
    print(json.dumps({"natural": out["natural"], "closed_vs_inject2": cmp}, indent=1, default=str))


if __name__ == "__main__":
    main()
