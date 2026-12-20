"""Pilot v4 data preparation (CPU Slurm job). PILOT_V4_PLAN.md §5.1.

New FineWeb-Edu sample-10BT shards 002/003/004 -> tokenized documents ([BOS] + ids, same tokenizer as v3) -> exact
dedup against EVERY v3 document (shards 000/001, incl. the v3 evaluation sets) and within the new shards ->
document-level split of the new documents (dev4 / confirm4 / stat4 / train4_ext) -> C4 en validation shard 1 -> cross4
-> 13-gram near-duplicate audit of every v4 evaluation document against the whole train4 stream (= train3 ++ train4_ext)
-> overlap with the v3 evaluation sets. train4 = train3.u16 (unchanged, sha256 re-checked) followed by train4_ext.u16.

Outputs: cache/pilot_v4/data/{train4_ext.u16, train4_ext_doc_offsets.npy, dev4.npz, confirm4.npz, stat4.npz,
cross4.npz}; manifests/pilot_v4/data_manifest.json.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "true"
os.environ.setdefault("RAYON_NUM_THREADS", os.environ.get("SLURM_CPUS_PER_TASK", "16"))
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from looprank.common import sha256_file  # noqa: E402
from v3_prep_data import (BOS, EOS, EVAL_MAX, EVAL_MIN, NGRAM, OVL_MAX, ngram_hashes, norm_hash,  # noqa: E402
                          tokenize_docs)

OUT = ROOT / "cache" / "pilot_v4" / "data"
DATA3 = ROOT / "cache" / "pilot_v3" / "data"
MAN = ROOT / "manifests" / "pilot_v4"
TOK = ROOT / "data" / "raw" / "tok_llama2_32k" / "tokenizer.json"
FW_OLD = [ROOT / "data" / "raw" / "fineweb_edu" / f"{s}.parquet" for s in ("000_00000", "001_00000")]
FW_NEW = [ROOT / "data" / "raw" / "fineweb_edu_v4" / f"{s}.parquet" for s in ("002_00000", "003_00000", "004_00000")]
HF_OID = {"002_00000.parquet": "547ae182d132c9f06b6ce63149567208ea9f57630bfd9b1a2938e504f0c9ebd7",
          "003_00000.parquet": "22184e6eb25759ddd97783751ffc73e1705dfa2542e630dae1f2a8bac8ee6ddb",
          "004_00000.parquet": "33557ddd87a07a4ae6fcaf7a4789c7b484e5cc0c273ca12a65b74200e6d8748b",
          "c4-validation.00001-of-00008.json.gz": "db4c23d7a336032de37dfe2f3ed39653c8afd94004d4e8d9c73c03222299292c"}
C4_OLD = ROOT / "data" / "raw" / "c4" / "c4-validation.00000-of-00008.json.gz"
C4_NEW = ROOT / "data" / "raw" / "c4_v4" / "c4-validation.00001-of-00008.json.gz"
SPLIT_SEED = 20261220_4
TARGETS = {"dev4": 1_000_000, "confirm4": 2_000_000, "stat4": 2_000_000}
CROSS_TARGET = 1_000_000
TRAIN3_SHA = json.loads((ROOT / "manifests" / "pilot_v3" / "data_manifest.json").read_text())["sets"]["train3"]["sha256"]


_E = None          # sorted unique eval 13-gram hashes, shared with the scan workers by fork (copy-on-write)


def _scan_chunk(args):
    path, s, e = args
    tr = np.memmap(path, dtype=np.uint16, mode="r")
    hh = ngram_hashes(np.asarray(tr[s: min(len(tr), e + NGRAM - 1)]))
    k = np.searchsorted(_E, hh)
    k[k == len(_E)] = 0
    return np.unique(k[_E[k] == hh])


def main():
    global _E
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=20000)
    ap.add_argument("--limit-docs", type=int, default=0, help="debug only (per new shard)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    MAN.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tok = Tokenizer.from_file(str(TOK))
    assert tok.get_vocab_size() == 32000 and tok.token_to_id("<s>") == BOS and tok.token_to_id("</s>") == EOS
    man = {"tokenizer": {"file": str(TOK.relative_to(ROOT)), "sha256": sha256_file(TOK), "same_as_v3": True},
           "sources": {}, "rules": {"split_seed": SPLIT_SEED, "eval_doc_len": [EVAL_MIN, EVAL_MAX], "targets": TARGETS,
                                    "cross_target": CROSS_TARGET, "ngram": NGRAM, "near_dup_max_overlap": OVL_MAX,
                                    "dedup": "blake2b-128 of lower-cased, whitespace-collapsed text; a new document is "
                                             "dropped if the hash occurs in shards 000/001 (all v3 documents) or earlier "
                                             "in 002-004; evaluation candidates must have no copy anywhere"}}
    # ---------------------------------------------------------------- train3 unchanged
    tr3 = DATA3 / "train3.u16"
    sha_tr3 = sha256_file(tr3)
    assert sha_tr3 == TRAIN3_SHA, (sha_tr3, TRAIN3_SHA)
    man["train3"] = {"file": str(tr3), "sha256": sha_tr3, "matches_v3_manifest": True}
    # ---------------------------------------------------------------- hashes of every v3 document (old shards)
    old_hash = {}
    for f in FW_OLD:
        pf = pq.ParquetFile(f)
        for rb in pf.iter_batches(batch_size=args.batch, columns=["text"]):
            for x in rb.column("text").to_pylist():
                h = norm_hash(x)
                old_hash[h] = old_hash.get(h, 0) + 1
        print(f"hashed {f.name} ({time.time() - t0:.0f}s)", flush=True)
    man["v3_shards_unique_hashes"] = len(old_hash)
    # ---------------------------------------------------------------- tokenize the new shards into one stream
    all_path = OUT / "fw4_all.u16"
    lens, hashes, ids, scores = [], [], [], []
    with open(all_path, "wb") as fout:
        for f in FW_NEW:
            sha = sha256_file(f)
            man["sources"][f.name] = {"sha256": sha, "hf_lfs_oid": HF_OID[f.name], "sha256_matches_hf": sha == HF_OID[f.name],
                                      "dataset": "HuggingFaceFW/fineweb-edu sample/10BT", "bytes": f.stat().st_size}
            assert sha == HF_OID[f.name], f.name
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
                if args.limit_docs and nd >= args.limit_docs:
                    break
            man["sources"][f.name]["n_docs"] = nd
            print(f"{f.name}: {nd} docs, total tokens so far {sum(lens):,} ({time.time() - t0:.0f}s)", flush=True)
    lens = np.asarray(lens, np.int64)
    offs = np.concatenate([[0], np.cumsum(lens)])
    allt = np.memmap(all_path, dtype=np.uint16, mode="r")
    assert len(allt) == offs[-1]
    N = len(lens)
    # ---------------------------------------------------------------- exact dedup (vs v3 and within v4)
    seen = set()
    dup_old = np.zeros(N, bool)
    dup_new = np.zeros(N, bool)
    count = {}
    for i, h in enumerate(hashes):
        count[h] = count.get(h, 0) + 1
        if h in old_hash:
            dup_old[i] = True
        elif h in seen:
            dup_new[i] = True
        else:
            seen.add(h)
    dup = dup_old | dup_new
    multi = np.array([count[h] > 1 or h in old_hash for h in hashes])
    man["dedup"] = {"n_docs_new": int(N), "dropped_dup_of_v3_doc": int(dup_old.sum()), "dropped_dup_within_new": int(dup_new.sum()),
                    "n_docs_with_copies": int(multi.sum()), "tokens_total_new": int(offs[-1]), "tokens_dropped": int(lens[dup].sum())}
    print("dedup", man["dedup"], flush=True)
    # ---------------------------------------------------------------- split of the new documents
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(N)
    split = np.full(N, "train4_ext", dtype=object)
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
    train_idx = np.nonzero(split == "train4_ext")[0]
    tr_path = OUT / "train4_ext.u16"
    tr_lens = lens[train_idx]
    tr_tokens = int(tr_lens.sum())
    out = np.memmap(tr_path, dtype=np.uint16, mode="w+", shape=(tr_tokens,))
    pos = 0
    for i in train_idx:
        out[pos: pos + lens[i]] = allt[offs[i]: offs[i + 1]]
        pos += lens[i]
    out.flush()
    del out
    np.save(OUT / "train4_ext_doc_offsets.npy", np.concatenate([[0], np.cumsum(tr_lens)]))
    print(f"train4_ext: {len(train_idx)} docs, {tr_tokens:,} tokens ({time.time() - t0:.0f}s)", flush=True)
    # ---------------------------------------------------------------- C4 cross4 candidates (validation shard 1)
    sha_c4 = sha256_file(C4_NEW)
    assert sha_c4 == HF_OID[C4_NEW.name]
    c4_old_hash = set()
    with gzip.open(C4_OLD, "rt") as f:
        for line in f:
            c4_old_hash.add(norm_hash(json.loads(line)["text"]))
    c4_docs = []
    with gzip.open(C4_NEW, "rt") as f:
        for line in f:
            c4_docs.append(json.loads(line)["text"])
    man["sources"][C4_NEW.name] = {"sha256": sha_c4, "hf_lfs_oid": HF_OID[C4_NEW.name], "sha256_matches_hf": True,
                                   "dataset": "allenai/c4 en validation shard 1 (cross3 used shard 0)", "n_docs": len(c4_docs)}
    c4_perm = np.random.default_rng(SPLIT_SEED + 1).permutation(len(c4_docs))
    fw_hash = set(old_hash) | seen
    c4_cand, got, c4_skip = [], 0, 0
    for i in c4_perm:
        if got >= 1.4 * CROSS_TARGET:
            break
        t = c4_docs[i]
        hh = norm_hash(t)
        if hh in fw_hash or hh in c4_old_hash:
            c4_skip += 1
            continue
        a = tokenize_docs(tok, [t])[0]
        if EVAL_MIN <= len(a) <= EVAL_MAX:
            c4_cand.append((int(i), a))
            got += len(a) - 1
    man["c4_exact_dup_skipped"] = c4_skip
    # ---------------------------------------------------------------- 13-gram near-dup audit vs the whole train4 stream
    eval_docs = {name: [allt[offs[i]: offs[i + 1]].copy() for i in sel[name]] for name in sel}
    eval_docs["cross4"] = [a for _, a in c4_cand]
    per_doc_h = {name: [np.unique(ngram_hashes(a)) for a in docs] for name, docs in eval_docs.items()}
    E = np.unique(np.concatenate([h for v in per_doc_h.values() for h in v]))
    _E = E
    found = np.zeros(len(E), bool)
    CH = 32_000_000
    import multiprocessing as mp
    tasks = []
    for src in (tr3, tr_path):
        n = len(np.memmap(src, dtype=np.uint16, mode="r"))
        tasks += [(str(src), s, min(n, s + CH)) for s in range(0, n, CH)]
    nproc = max(1, min(16, int(os.environ.get("SLURM_CPUS_PER_TASK", "8")) // 2))
    with mp.get_context("fork").Pool(nproc) as pool:
        for i, idx in enumerate(pool.imap_unordered(_scan_chunk, tasks)):
            found[idx] = True
            if (i + 1) % 20 == 0:
                print(f"  13-gram scan {i + 1}/{len(tasks)} chunks ({time.time() - t0:.0f}s)", flush=True)
    print(f"  13-gram scan of train3 + train4_ext done, {len(tasks)} chunks x {CH:,} tokens, {nproc} procs "
          f"({time.time() - t0:.0f}s)", flush=True)
    overlap, keep = {}, {}
    for name, hs in per_doc_h.items():
        frac = np.array([found[np.searchsorted(E, h)].mean() if len(h) else 0.0 for h in hs])
        overlap[name] = frac
        keep[name] = frac < OVL_MAX
    # overlap with each other and with the v3 evaluation sets
    v3sets = {}
    for n3 in ("dev3", "confirm3", "stat3", "cross3"):
        z = np.load(DATA3 / f"{n3}.npz")
        t3, o3 = z["tokens"], z["offsets"]
        v3sets[n3] = np.unique(np.concatenate([ngram_hashes(t3[o3[j]:o3[j + 1]]) for j in range(len(o3) - 1)]))
    sets = {name: (np.unique(np.concatenate(hs)) if hs else np.zeros(0, np.uint64)) for name, hs in per_doc_h.items()}
    cross_ovl = {}
    names = list(sets)
    for a_i, a in enumerate(names):
        for b in names[a_i + 1:]:
            cross_ovl[f"{a}|{b}"] = float(np.isin(sets[a], sets[b]).mean())
        for n3, s3 in v3sets.items():
            cross_ovl[f"{a}|{n3}"] = float(np.isin(sets[a], s3).mean())
    man["overlap"] = {name: {"mean_13gram_frac_in_train4": float(v.mean()), "max": float(v.max()),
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
                  {"removed_near_dup": int((~keep[name]).sum()), "source": "fineweb-edu 002-004 (new in v4)"})
    cdocs, cids, got = [], [], 0
    for (i, a), k in zip(c4_cand, keep["cross4"]):
        if not k:
            continue
        if got >= CROSS_TARGET:
            break
        cdocs.append(a)
        cids.append(f"c4val1-{i}")
        got += len(a) - 1
    write_set("cross4", cdocs, cids, {"removed_near_dup": int((~keep["cross4"]).sum()), "source": C4_NEW.name})
    n3 = json.loads((ROOT / "manifests" / "pilot_v3" / "data_manifest.json").read_text())["sets"]["train3"]
    man["sets"]["train4_ext"] = {"file": str(tr_path.relative_to(ROOT)), "n_docs": int(len(train_idx)), "n_tokens": tr_tokens,
                                 "sha256": sha256_file(tr_path),
                                 "doc_ids_sha256": hashlib.sha256("\n".join(ids[i] for i in train_idx).encode()).hexdigest(),
                                 "mean_doc_len": float(tr_lens.mean())}
    tot = n3["n_tokens"] + tr_tokens
    man["sets"]["train4"] = {"composition": ["cache/pilot_v3/data/train3.u16", "cache/pilot_v4/data/train4_ext.u16"],
                             "n_docs": int(n3["n_docs"] + len(train_idx)), "n_tokens": int(tot),
                             "n_windows_513": int((tot - 1) // 512), "steps_per_epoch_65536": int(((tot - 1) // 512) // 128),
                             "note": "train4 = train3 ++ train4_ext; one epoch = steps_per_epoch steps; no window is repeated"}
    man["fineweb_score_mean_train4_ext"] = float(np.mean([scores[i] for i in train_idx]))
    man["elapsed_s"] = time.time() - t0
    os.remove(all_path)
    (MAN / "data_manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man["sets"], indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
