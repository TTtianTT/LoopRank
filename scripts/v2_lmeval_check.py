"""Pilot v2 Stage 13: official lm-evaluation-harness cross-check of the HellaSwag scorer (GPU, full model only).

  scripts/slurm/submit_v2.sh --name lmeval-check --time 00:20:00 -- scripts/v2_lmeval_check.py [--n 200]

Uses the first n items of the v1 historical HellaSwag validation set (never mc2_* confirmation items):
1. the harness's own `process_docs` on the raw validation rows must reproduce our query / choice strings;
2. per-choice log-likelihoods from the harness `HFLM.loglikelihood` (requests (query, ' ' + choice), the harness
   default: no BOS) vs our v1 scorer with BOS (the scorer used for every v1/v2 result) and without BOS;
3. agreement of acc / acc_norm predictions and of correctness.
The harness is imported from .venv-lmeval/site (installed by v2_lmeval_setup.py); nothing else changes.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".venv-lmeval" / "site"))
sys.path.insert(1, str(ROOT / "src"))
from looprank import mc as MC  # noqa: E402
from looprank.common import DATA, RES2, job_info, write_json  # noqa: E402
from looprank.data import HELLASWAG_VAL  # noqa: E402
from looprank.loops import OuroLoop, Policy  # noqa: E402
from looprank.model_io import load_model, load_tokenizer  # noqa: E402


def preds(items, rows, ll):
    acc, accn = MC.accuracy(items, rows, ll)
    n = len(items)
    pa, pn = np.zeros(n, int), np.zeros(n, int)
    best, bestn = np.full(n, -np.inf), np.full(n, -np.inf)
    for k, (i, j, _, _, _, ch) in enumerate(rows):
        if ll[k] > best[i]:
            best[i], pa[i] = ll[k], j
        if ll[k] / max(ch, 1) > bestn[i]:
            bestn[i], pn[i] = ll[k] / max(ch, 1), j
    return acc, accn, pa, pn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    t0 = time.time()
    import lm_eval
    from datasets import Dataset
    from lm_eval.api.instance import Instance
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks.hellaswag import utils as HU

    out = {"lm_eval_version": getattr(lm_eval, "__version__", "?"), "lm_eval_file": lm_eval.__file__, "n": a.n}
    items = MC.load_mc(DATA / "mc_hellaswag.jsonl.gz")[: a.n]
    raw = Dataset.from_file(str(HELLASWAG_VAL)).select(range(a.n))
    docs = HU.process_docs(raw)
    same_q = [d["query"] == it["context"] for d, it in zip(docs, items)]
    same_c = [list(d["choices"]) == it["choices"] for d, it in zip(docs, items)]
    same_g = [int(d["gold"]) == it["gold"] for d, it in zip(docs, items)]
    out["strings_match"] = {"query": float(np.mean(same_q)), "choices": float(np.mean(same_c)), "gold": float(np.mean(same_g))}
    tok = load_tokenizer("ByteDance/Ouro-1.4B")
    model = load_model("ByteDance/Ouro-1.4B")
    # the harness calls model(inps) without use_cache; Ouro's cache class does not work with transformers 4.54, and
    # every project evaluation uses use_cache=False (MODEL_AUDIT.md) -> same forward path, no scoring change
    model.config.use_cache = False
    out["use_cache_forced_false"] = True
    # --- harness
    lm_h = HFLM(pretrained=model, tokenizer=tok, batch_size=16, max_length=2048)
    out["harness_add_bos_token"] = bool(getattr(lm_h, "add_bos_token", False))
    reqs = []
    for i, d in enumerate(docs):
        for j, ch in enumerate(d["choices"]):
            reqs.append(Instance(request_type="loglikelihood", doc=d, arguments=(d["query"], " " + ch), idx=j,
                                 metadata=("hellaswag", i, 1)))
    tt = time.time()
    res = lm_h.loglikelihood(reqs)
    out["harness_seconds"] = time.time() - tt
    ll_h = np.array([r[0] for r in res], np.float64)
    # --- ours (v1 scorer with BOS, and without BOS)
    lm = OuroLoop(model)
    ll_b, rows = MC.score(lm, items, [Policy("full4")])
    nob = [{**it, "enc": [{**e, "ids": e["ids"][1:], "cont_start": e["cont_start"] - 1} for e in it["enc"]]} for it in items]
    ll_n, rows_n = MC.score(lm, nob, [Policy("full4")])
    ll_b, ll_n = ll_b["full4"], ll_n["full4"]
    assert [(r[0], r[1]) for r in rows] == [(i, j) for i, d in enumerate(docs) for j in range(len(d["choices"]))]
    # harness tokenisation of the continuation (to explain differences)
    cont_h = [len(lm_h.tok_encode(" " + ch)) for d in docs for ch in d["choices"]]
    out["cont_len_equal_frac"] = float(np.mean([c == r[4] for c, r in zip(cont_h, rows)]))
    res_tab = {}
    P = {"harness": preds(items, rows, ll_h), "ours_bos": preds(items, rows, ll_b), "ours_nobos": preds(items, rows, ll_n)}
    for k, (acc, accn, pa, pn) in P.items():
        res_tab[k] = {"acc": float(acc.mean() * 100), "acc_norm": float(accn.mean() * 100)}
    for k in ("ours_bos", "ours_nobos"):
        res_tab[f"harness_vs_{k}"] = {
            "ll_max_abs_diff": float(np.abs(ll_h - (ll_b if k == "ours_bos" else ll_n)).max()),
            "ll_mean_abs_diff": float(np.abs(ll_h - (ll_b if k == "ours_bos" else ll_n)).mean()),
            "pred_agree_acc": float((P["harness"][2] == P[k][2]).mean()),
            "pred_agree_acc_norm": float((P["harness"][3] == P[k][3]).mean()),
            "correct_agree_acc_norm": float((P["harness"][1] == P[k][1]).mean()),
        }
    out["results"] = res_tab
    od = RES2 / "hs_diag"
    od.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"item": [r[0] for r in rows], "choice": [r[1] for r in rows], "ll_harness": ll_h, "ll_ours_bos": ll_b,
                  "ll_ours_nobos": ll_n}).to_parquet(od / "lmeval_rows.parquet")
    out["elapsed_s"] = time.time() - t0
    write_json(od / "lmeval_check.json", out)
    job_info({"script": "v2_lmeval_check"})
    print(out)


if __name__ == "__main__":
    main()
