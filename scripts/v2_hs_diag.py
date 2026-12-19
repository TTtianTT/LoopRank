"""Pilot v2 Stage 13 HellaSwag mechanism diagnostics (GPU). Uses ONLY the v1 historical HellaSwag validation items
(never mc2_* confirmation items). Diagnostics only: the confirmation scorer stays the v1 scorer (no post-hoc change).

  scripts/slurm/submit_v2.sh --name hsdiag --time 00:30:00 -- scripts/v2_hs_diag.py [--n 2000]

1. scoring audit: tokenizer boundary (context tokens are a prefix of tok(ctx + ' ' + choice)), first continuation token
   carries the leading space, trailing whitespace, acc_norm length = len(choice) in characters, right padding / shift
   (batched vs one-row-at-a-time scores), BOS vs no-BOS;
2. per-row log-likelihoods (sum and first continuation token) for full 4/3/2 loops and b1+b2 bottlenecks
   (PCA r128/r512, v1 learned r128_big, random r128), and position-restricted variants:
     ctxonly  - bottleneck only on positions 0..cs-2 (outputs never scored; reach the continuation only via attention)
     scoredonly - bottleneck only on positions cs-1..end (the positions whose outputs score the continuation)
   where cs = first continuation position.
Writes results/pilot_v2/hs_diag/{audit.json, rows.parquet}.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank import mc as MC  # noqa: E402
from looprank.bases import BasisBank, random_basis  # noqa: E402
from looprank.common import CACHE, DATA, RES2, job_info, seed_for, write_json  # noqa: E402
from looprank.geometry import MaskedTransition  # noqa: E402
from looprank.loops import OuroLoop, Policy, Transition  # noqa: E402
from looprank.model_io import load_model, load_tokenizer, param_fingerprint  # noqa: E402

OUT = RES2 / "hs_diag"


def drop_bos(items):
    out = []
    for it in items:
        it2 = dict(it)
        it2["enc"] = [{**e, "ids": e["ids"][1:], "cont_start": e["cont_start"] - 1} for e in it["enc"]]
        out.append(it2)
    return out


def audit(tok, items):
    a = {"n_items": len(items)}
    enc = [e for it in items for e in it["enc"]]
    # context tokens (encoded alone) must equal the prefix of the stored sequence after BOS (harness split rule)
    ok = []
    for it in items:
        ce = tok.encode(it["context"])
        ok += [e["ids"][1:e["cont_start"]] == ce for e in it["enc"]]
    a["prefix_ok_frac"] = float(np.mean(ok))
    first = [tok.convert_ids_to_tokens(e["ids"][e["cont_start"]]) for e in enc]
    a["first_cont_token_has_space_frac"] = float(np.mean([t.startswith("Ġ") for t in first]))
    a["ctx_trailing_ws"] = int(sum(it["context"] != it["context"].rstrip() for it in items))
    a["choice_lead_or_trail_ws"] = int(sum(c != c.strip() for it in items for c in it["choices"]))
    a["char_len_is_len_choice_frac"] = float(np.mean([e["char_len"] == len(c) for it in items
                                                      for e, c in zip(it["enc"], it["choices"])]))
    a["bos_first_frac"] = float(np.mean([e["ids"][0] == tok.bos_token_id for e in enc]))
    # re-tokenisation round trip of the whole sequence
    rt = []
    for it in items[:500]:
        for e, c in zip(it["enc"], it["choices"]):
            rt.append(tok.encode(it["context"] + " " + c) == e["ids"][1:])
    a["retok_roundtrip_frac_first500"] = float(np.mean(rt))
    clen = np.array([e["cont_len"] for e in enc])
    xlen = np.array([e["cont_start"] for e in enc])
    a["cont_tokens_mean_max"] = [float(clen.mean()), int(clen.max())]
    a["ctx_tokens_mean_max"] = [float(xlen.mean()), int(xlen.max())]
    gold_c = [it["enc"][it["gold"]]["char_len"] for it in items]
    other_c = [e["char_len"] for it in items for j, e in enumerate(it["enc"]) if j != it["gold"]]
    a["gold_vs_other_char_len"] = [float(np.mean(gold_c)), float(np.mean(other_c))]
    a["gold_is_longest_frac"] = float(np.mean([np.argmax([e["char_len"] for e in it["enc"]]) == it["gold"] for it in items]))
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer("ByteDance/Ouro-1.4B")
    items = MC.load_mc(DATA / "mc_hellaswag.jsonl.gz", a.n, seed_for("v2-hs-diag"))
    au = audit(tok, items)
    print("audit", au, flush=True)
    model = load_model("ByteDance/Ouro-1.4B")
    fp0 = param_fingerprint(model)
    lm = OuroLoop(model)
    bank = BasisBank("wt_calib")
    U1 = torch.load(CACHE / "bases" / "learned_r128_cpca_big.pt", weights_only=False)["U"].float().cuda()
    Us = {"pca_r128": bank.top("cpool23", 128), "pca_r512": bank.top("cpool23", 512), "v1_r128_big": U1,
          "rand_r128_s0": random_basis(0, 128)}
    pols = [Policy("full4"), Policy("full3", readout_at=3), Policy("full2", readout_at=2)]
    masked = {}
    for nm, U in Us.items():
        pols.append(Policy(f"bn|{nm}", {k: Transition("bottleneck", U=U) for k in (1, 2)}))
        if nm != "pca_r512":
            for where in ("ctxonly", "scoredonly"):
                tr = {k: MaskedTransition(Transition("bottleneck", U=U)) for k in (1, 2)}
                masked[f"{where}|{nm}"] = (where, tr)
                pols.append(Policy(f"{where}|{nm}", tr))

    def on_batch(sel, ids, am, rows):
        n = ids.shape[1]
        pos = torch.arange(n).unsqueeze(0)
        cs = torch.tensor([rows[k][3] for k in sel]).unsqueeze(1)
        m_ctx = (pos < cs - 1) & am.bool()
        m_sc = (pos >= cs - 1) & am.bool()
        for where, tr in masked.values():
            for t in tr.values():
                t.mask = m_ctx if where == "ctxonly" else m_sc

    first = {}
    tt = time.time()
    ll, rows = MC.score(lm, items, pols, on_batch=on_batch, first=first)
    print("main scoring", time.time() - tt, flush=True)
    # no-BOS variants (harness default adds no BOS)
    nb = [Policy("nobos|full4"), Policy("nobos|bn|pca_r128", {k: Transition("bottleneck", U=Us["pca_r128"]) for k in (1, 2)}),
          Policy("nobos|full2", readout_at=2)]
    first_nb = {}
    ll_nb, _ = MC.score(lm, drop_bos(items), nb, first=first_nb)
    # batched vs single-row scores (padding / shift check) on the first 40 rows
    sub = items[:10]
    ll_b, rows_b = MC.score(lm, sub, pols[:1] + pols[3:4])
    ll_1, rows_1 = MC.score(lm, sub, pols[:1] + pols[3:4], batch_tokens=1)
    au["batched_vs_single_row_maxabs_ll"] = {p.name: float(np.abs(ll_b[p.name] - ll_1[p.name]).max()) for p in pols[:1] + pols[3:4]}
    df = pd.DataFrame({"item": [r[0] for r in rows], "choice": [r[1] for r in rows], "cont_len": [r[4] for r in rows],
                       "char_len": [r[5] for r in rows], "ctx_len": [r[3] for r in rows]})
    df["gold"] = [items[r[0]]["gold"] for r in rows]
    df["id"] = [items[r[0]]["id"] for r in rows]
    for k, v in ll.items():
        df[f"ll|{k}"] = v
        df[f"ll1|{k}"] = first[k]
    for k, v in ll_nb.items():
        df[f"ll|{k}"] = v
        df[f"ll1|{k}"] = first_nb[k]
    df.to_parquet(OUT / "rows.parquet")
    au["frozen_backbone_ok"] = fp0 == param_fingerprint(model)
    au["elapsed_s"] = time.time() - t0
    au["policies"] = [p.name for p in pols + nb]
    write_json(OUT / "audit.json", au)
    job_info({"script": "v2_hs_diag"})
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
