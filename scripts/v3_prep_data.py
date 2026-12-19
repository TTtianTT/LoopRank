"""Pilot v3 Stage 15 data preparation (CPU Slurm job). PILOT_V3_PLAN.md §3.

FineWeb-Edu sample-10BT shards 000/001 -> tokenized documents ([BOS] + ids) -> exact dedup -> document-level split
(dev3 / confirm3 / stat3 / train3) -> 13-gram near-duplicate audit of the evaluation documents against train3 ->
C4 cross3. Outputs go to cache/pilot_v3/data (symlink to /export/home4); the manifest goes to manifests/pilot_v3.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "true"          # env.sh disables it for the v1/v2 jobs
os.environ.setdefault("RAYON_NUM_THREADS", os.environ.get("SLURM_CPUS_PER_TASK", "16"))
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looprank.common import sha256_file  # noqa: E402

OUT = ROOT / "cache" / "pilot_v3" / "data"
MAN = ROOT / "manifests" / "pilot_v3"
TOK = ROOT / "data" / "raw" / "tok_llama2_32k" / "tokenizer.json"
FW = [ROOT / "data" / "raw" / "fineweb_edu" / f"{s}.parquet" for s in ("000_00000", "001_00000")]
C4 = ROOT / "data" / "raw" / "c4" / "c4-validation.00000-of-00008.json.gz"
BOS, EOS = 1, 2
SPLIT_SEED = 20261219_3
EVAL_MIN, EVAL_MAX = 64, 8192           # eval documents: 64..8192 tokens incl. BOS (rule fixed before any eval)
TARGETS = {"dev3": 1_000_000, "confirm3": 2_000_000, "stat3": 2_000_000}
CROSS_TARGET = 1_000_000
NGRAM, OVL_MAX = 13, 0.5
P = np.uint64(1099511628211)
_ws = re.compile(r"\s+")


def norm_hash(text: str) -> bytes:
    return hashlib.blake2b(_ws.sub(" ", text.strip().lower()).encode("utf-8", "ignore"), digest_size=16).digest()


def tokenize_docs(tok, texts):
    enc = tok.encode_batch(texts, add_special_tokens=False)
    return [np.asarray([BOS] + e.ids, dtype=np.uint16) for e in enc]


def ngram_hashes(t: np.ndarray, n=NGRAM) -> np.ndarray:
    t = t.astype(np.uint64)
    if len(t) < n:
        return np.zeros(0, np.uint64)
    h = np.zeros(len(t) - n + 1, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n):
            h = h * P + t[j: len(t) - n + 1 + j]
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=20000)
    ap.add_argument("--limit-docs", type=int, default=0, help="debug only")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    MAN.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tok = Tokenizer.from_file(str(TOK))
    assert tok.get_vocab_size() == 32000 and tok.token_to_id("<s>") == BOS and tok.token_to_id("</s>") == EOS
    man = {"tokenizer": {"file": str(TOK.relative_to(ROOT)), "sha256": sha256_file(TOK), "vocab": tok.get_vocab_size(),
                         "source": "TinyLlama/TinyLlama_v1.1@ff3c701f2424c7625fdefb9dd470f45ef18b02d6 (Llama-2 32K SP-BPE)",
                         "bos": BOS, "eos": EOS, "doc_format": "[BOS] + encode(text, add_special_tokens=False)"},
           "sources": {}, "rules": {"split_seed": SPLIT_SEED, "eval_doc_len": [EVAL_MIN, EVAL_MAX], "targets": TARGETS,
                                    "ngram": NGRAM, "near_dup_max_overlap": OVL_MAX,
                                    "dedup": "blake2b-128 of lower-cased, whitespace-collapsed text; first occurrence kept"}}

    # ---------------------------------------------------------------- pass 1: tokenize FineWeb-Edu into one stream
    all_path = OUT / "fw_all.u16"
    lens, hashes, ids, scores = [], [], [], []
    with open(all_path, "wb") as fout:
        for f in FW:
            man["sources"][f.name] = {"sha256": sha256_file(f), "dataset": "HuggingFaceFW/fineweb-edu sample/10BT",
                                      "bytes": f.stat().st_size}
            pf = pq.ParquetFile(f)
            nd = 0
            for rb in pf.iter_batches(batch_size=args.batch, columns=["text", "id", "score"]):
                texts = rb.column("text").to_pylist()
                arrs = tokenize_docs(tok, texts)
                for a in arrs:
                    fout.write(a.tobytes())
                lens.extend(len(a) for a in arrs)
                hashes.extend(norm_hash(x) for x in texts)
                ids.extend(rb.column("id").to_pylist())
                scores.extend(rb.column("score").to_pylist())
                nd += len(texts)
                if args.limit_docs and len(lens) >= args.limit_docs:
                    break
            man["sources"][f.name]["n_docs"] = nd
            print(f"{f.name}: {nd} docs, total tokens so far {sum(lens):,}  ({time.time() - t0:.0f}s)", flush=True)
            if args.limit_docs and len(lens) >= args.limit_docs:
                break
    lens = np.asarray(lens, np.int64)
    offs = np.concatenate([[0], np.cumsum(lens)])
    allt = np.memmap(all_path, dtype=np.uint16, mode="r")
    assert len(allt) == offs[-1]
    N = len(lens)
    # ---------------------------------------------------------------- exact dedup
    first = {}
    dup = np.zeros(N, bool)
    count = {}
    for i, h in enumerate(hashes):
        count[h] = count.get(h, 0) + 1
        if h in first:
            dup[i] = True
        else:
            first[h] = i
    multi = np.array([count[h] > 1 for h in hashes])
    man["dedup"] = {"n_docs": int(N), "n_exact_dup_dropped": int(dup.sum()), "n_docs_with_copies": int(multi.sum()),
                    "tokens_total": int(offs[-1]), "tokens_dropped": int(lens[dup].sum())}
    print("dedup", man["dedup"], flush=True)
    # ---------------------------------------------------------------- split
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(N)
    split = np.full(N, "train3", dtype=object)
    split[dup] = "drop"
    cursor = 0
    sel = {}
    for name, target in TARGETS.items():
        got, chosen = 0, []
        while got < target:
            i = perm[cursor]
            cursor += 1
            if dup[i] or multi[i] or not (EVAL_MIN <= lens[i] <= EVAL_MAX):
                continue
            chosen.append(i)
            got += lens[i] - 1
        sel[name] = np.asarray(chosen)
        split[chosen] = name
    train_idx = np.nonzero(split == "train3")[0]           # original order
    # ---------------------------------------------------------------- train3 stream
    tr_path = OUT / "train3.u16"
    tr_lens = lens[train_idx]
    tr_tokens = int(tr_lens.sum())
    out = np.memmap(tr_path, dtype=np.uint16, mode="w+", shape=(tr_tokens,))
    pos = 0
    for i in train_idx:
        out[pos: pos + lens[i]] = allt[offs[i]: offs[i + 1]]
        pos += lens[i]
    out.flush()
    del out
    np.save(OUT / "train3_doc_offsets.npy", np.concatenate([[0], np.cumsum(tr_lens)]))
    print(f"train3: {len(train_idx)} docs, {tr_tokens:,} tokens ({time.time() - t0:.0f}s)", flush=True)

    # ---------------------------------------------------------------- C4 cross3 candidates
    c4_docs = []
    with gzip.open(C4, "rt") as f:
        for line in f:
            c4_docs.append(json.loads(line)["text"])
    man["sources"][C4.name] = {"sha256": sha256_file(C4), "dataset": "allenai/c4 en validation shard 0", "n_docs": len(c4_docs)}
    c4_rng = np.random.default_rng(SPLIT_SEED + 1)
    c4_perm = c4_rng.permutation(len(c4_docs))
    fw_hash = set(hashes)
    c4_cand, got = [], 0
    for i in c4_perm:
        if got >= 1.4 * CROSS_TARGET:          # over-select, near-dup filter below, then trim to target in order
            break
        t = c4_docs[i]
        if norm_hash(t) in fw_hash:
            continue
        a = tokenize_docs(tok, [t])[0]
        if EVAL_MIN <= len(a) <= EVAL_MAX:
            c4_cand.append((int(i), a))
            got += len(a) - 1

    # ---------------------------------------------------------------- 13-gram near-dup audit vs train3
    eval_docs = {name: [allt[offs[i]: offs[i + 1]].copy() for i in sel[name]] for name in sel}
    eval_docs["cross3"] = [a for _, a in c4_cand]
    per_doc_h = {name: [np.unique(ngram_hashes(a)) for a in docs] for name, docs in eval_docs.items()}
    E = np.unique(np.concatenate([h for v in per_doc_h.values() for h in v]))
    found = np.zeros(len(E), bool)
    tr = np.memmap(tr_path, dtype=np.uint16, mode="r")
    CH = 64_000_000
    for s in range(0, len(tr), CH):
        hh = ngram_hashes(np.asarray(tr[s: min(len(tr), s + CH + NGRAM - 1)]))
        k = np.searchsorted(E, hh)
        k[k == len(E)] = 0
        hit = E[k] == hh
        found[k[hit]] = True
        print(f"  13-gram scan {min(len(tr), s + CH):,}/{len(tr):,} ({time.time() - t0:.0f}s)", flush=True)
    overlap = {}
    keep = {}
    for name, hs in per_doc_h.items():
        frac = np.array([found[np.searchsorted(E, h)].mean() if len(h) else 0.0 for h in hs])
        overlap[name] = frac
        keep[name] = frac < OVL_MAX
    # cross-split overlap between eval sets (13-gram sets)
    sets = {name: set() for name in per_doc_h}
    cross_ovl = {}
    for name, hs in per_doc_h.items():
        sets[name] = np.unique(np.concatenate(hs)) if hs else np.zeros(0, np.uint64)
    names = list(sets)
    for a_i, a in enumerate(names):
        for b in names[a_i + 1:]:
            cross_ovl[f"{a}|{b}"] = float(np.isin(sets[a], sets[b]).mean())
    man["overlap"] = {name: {"mean_13gram_frac_in_train3": float(v.mean()), "max": float(v.max()),
                             "n_ge_0.5_removed": int((v >= OVL_MAX).sum()), "n_ge_0.2": int((v >= 0.2).sum())}
                      for name, v in overlap.items()}
    man["overlap"]["between_eval_sets_13gram_frac"] = cross_ovl
    print("overlap", json.dumps(man["overlap"], indent=1), flush=True)

    # ---------------------------------------------------------------- write eval sets
    man["sets"] = {}

    def write_set(name, docs, doc_ids, extra=None):
        toks = np.concatenate(docs).astype(np.uint16)
        o = np.concatenate([[0], np.cumsum([len(a) for a in docs])]).astype(np.int64)
        path = OUT / f"{name}.npz"
        np.savez(path, tokens=toks, offsets=o, doc_ids=np.asarray(doc_ids))
        man["sets"][name] = {"file": str(path.relative_to(ROOT)), "sha256": sha256_file(path), "n_docs": len(docs),
                             "n_tokens_incl_bos": int(o[-1]), "n_valid_tokens": int(o[-1] - len(docs)),
                             "doc_ids_sha256": hashlib.sha256("\n".join(map(str, doc_ids)).encode()).hexdigest(),
                             **(extra or {})}

    for name in TARGETS:
        idx = sel[name][keep[name]]
        write_set(name, [allt[offs[i]: offs[i + 1]].copy() for i in idx], [ids[i] for i in idx],
                  {"removed_near_dup": int((~keep[name]).sum())})
    cdocs, cids, got = [], [], 0
    for (i, a), k in zip(c4_cand, keep["cross3"]):
        if not k:
            continue
        if got >= CROSS_TARGET:
            break
        cdocs.append(a)
        cids.append(f"c4val0-{i}")
        got += len(a) - 1
    write_set("cross3", cdocs, cids, {"removed_near_dup": int((~keep["cross3"]).sum()), "source": C4.name})
    man["sets"]["train3"] = {"file": str(tr_path.relative_to(ROOT)), "n_docs": int(len(train_idx)), "n_tokens": tr_tokens,
                             "n_windows_513": int((tr_tokens - 1) // 512), "sha256": sha256_file(tr_path),
                             "doc_ids_sha256": hashlib.sha256("\n".join(ids[i] for i in train_idx).encode()).hexdigest(),
                             "mean_doc_len": float(tr_lens.mean())}
    man["fineweb_score_mean_train3"] = float(np.mean([scores[i] for i in train_idx]))
    man["elapsed_s"] = time.time() - t0
    os.remove(all_path)
    (MAN / "data_manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man["sets"], indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
