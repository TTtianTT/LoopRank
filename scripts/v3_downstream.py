"""Stage 20 downstream evaluation (PILOT_V3_PLAN.md §12) for Pilot v3 checkpoints (GPU).

Tasks: BLiMP (67 subsets x 1000 minimal pairs; chance 50 %), LAMBADA (OpenAI en; greedy last-word accuracy and
target NLL), PIQA / ARC-Easy / HellaSwag (v2 mc2_* items; acc and acc_norm = sum log p / byte length of " "+choice,
as in lm-eval-harness). Sequences are [BOS] + tokens, truncated from the left to 512 tokens.

    scripts/v3_downstream.py --ckpts a.pt,b.pt --stage confirm
Per-item results -> cache/pilot_v3/downstream/ (not committed); aggregates -> results/pilot_v3/<stage>/downstream/.
"""
import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looprank.pretrain.model import ArchConfig, LMConfig, LoopLM  # noqa: E402
from looprank.pretrain.train import RES3  # noqa: E402

dev = "cuda"
BOS = 1
TOK = Tokenizer.from_file(str(ROOT / "data" / "raw" / "tok_llama2_32k" / "tokenizer.json"))
CACHE = ROOT / "cache" / "pilot_v3" / "downstream"


def enc(s):
    return TOK.encode(s, add_special_tokens=False).ids


def pair(ctx, cont):
    """[BOS]+enc(ctx), continuation tokens = enc(ctx+cont) beyond the longest common prefix with enc(ctx)."""
    a = [BOS] + enc(ctx)
    b = [BOS] + enc(ctx + cont)
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    k = min(k, len(b) - 1)
    return b, k          # full sequence, index of first continuation token


def build_items():
    items = []        # (task, item_id, choice_idx, full_ids, cont_start, norm_len, gold)
    for task in ("hellaswag", "piqa", "arc_easy"):
        with gzip.open(ROOT / "data" / "processed" / f"mc2_{task}.jsonl.gz", "rt") as f:
            for line in f:
                it = json.loads(line)
                for ci_, ch in enumerate(it["choices"]):
                    full, k = pair(it["context"], " " + ch)
                    items.append((task, it["id"], ci_, full, k, len((" " + ch).encode()), it["gold"]))
    for p in sorted((ROOT / "data" / "raw" / "blimp").glob("*.parquet")):
        t = pq.read_table(p).to_pylist()
        for j, row in enumerate(t):
            for ci_, key in enumerate(("sentence_good", "sentence_bad")):
                full = [BOS] + enc(row[key])
                items.append(("blimp", f"{p.stem}-{j}", ci_, full, 1, 1, 0))
    with open(ROOT / "data" / "raw" / "lambada" / "lambada_test_en.jsonl") as f:
        for j, line in enumerate(f):
            text = json.loads(line)["text"]
            ctx, last = text.rsplit(" ", 1)
            full, k = pair(ctx, " " + last)
            items.append(("lambada", f"lambada-{j}", 0, full, k, 1, 0))
    return items


@torch.no_grad()
def score(m: LoopLM, items, bs=128):
    out_lp = np.zeros(len(items))
    out_greedy = np.zeros(len(items), bool)
    order = np.argsort([len(it[3]) for it in items])
    for s in range(0, len(items), bs):
        idx = order[s:s + bs]
        seqs = []
        for i in idx:
            full, k = items[i][3], items[i][4]
            cut = max(0, len(full) - 512)
            seqs.append((full[cut:], max(1, k - cut)))
        L = max(len(q) for q, _ in seqs)
        X = torch.zeros(len(seqs), L, dtype=torch.long)
        for j, (q, _) in enumerate(seqs):
            X[j, :len(q)] = torch.tensor(q)
        X = X.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = m(X)
        lp = torch.log_softmax(lg.float(), -1)
        for j, (q, k) in enumerate(seqs):
            tgt = torch.tensor(q[k:], device=dev)
            pos = torch.arange(k - 1, len(q) - 1, device=dev)
            lpj = lp[j, pos]
            out_lp[idx[j]] = float(lpj.gather(-1, tgt[:, None]).sum())
            out_greedy[idx[j]] = bool((lpj.argmax(-1) == tgt).all())
    return out_lp, out_greedy


def aggregate(items, lp, greedy):
    tasks = {}
    by = {}
    for i, it in enumerate(items):
        by.setdefault((it[0], it[1]), []).append(i)
    res = {}
    per_item = {}
    for (task, iid), ix in by.items():
        if task == "lambada":
            i = ix[0]
            per_item.setdefault(task, []).append((float(greedy[i]), -lp[i], len(items[i][3]) - items[i][4]))
            continue
        lps = np.array([lp[i] for i in ix])
        gold = items[ix[0]][6]
        if task == "blimp":
            per_item.setdefault(task, []).append((float(lps[0] > lps[1]),))
            continue
        norm = np.array([items[i][5] for i in ix], float)
        per_item.setdefault(task, []).append((float(np.argmax(lps) == gold), float(np.argmax(lps / norm) == gold)))
    for task, v in per_item.items():
        a = np.array(v)
        if task == "lambada":
            res[task] = {"acc": float(a[:, 0].mean()), "target_nll_per_token": float(a[:, 1].sum() / a[:, 2].sum()), "n": len(a)}
        elif task == "blimp":
            res[task] = {"acc": float(a[:, 0].mean()), "n": len(a)}
        else:
            res[task] = {"acc": float(a[:, 0].mean()), "acc_norm": float(a[:, 1].mean()), "n": len(a)}
    return res, per_item


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--stage", default="confirm")
    args = ap.parse_args()
    t0 = time.time()
    items = build_items()
    print(f"{len(items)} scored sequences built in {time.time() - t0:.0f}s", flush=True)
    od = RES3 / args.stage / "downstream"
    od.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    for ck in args.ckpts.split(","):
        t1 = time.time()
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        cfg = sd["cfg"]
        m = LoopLM(LMConfig(**cfg["lm"]), ArchConfig(**cfg["arch"]), seed=cfg["seed"]).to(dev)
        m.load_state_dict(sd["model"])
        m.eval()
        m.stack_fn = torch.compile(m.stack, dynamic=True)
        lp, greedy = score(m, items)
        res, per_item = aggregate(items, lp, greedy)
        res["_elapsed_s"] = time.time() - t1
        (od / f"{cfg['name']}.json").write_text(json.dumps({"ckpt": ck, "name": cfg["name"], "results": res}, indent=1))
        np.savez(CACHE / f"{args.stage}__{cfg['name']}.npz", **{k: np.array(v) for k, v in per_item.items()})
        print(cfg["name"], json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
