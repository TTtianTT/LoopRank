"""Pilot v5 data preparation (CPU Slurm job). PILOT_V5_PLAN.md §6.

train5 = train4 (train3.u16 ++ train4_ext.u16, unchanged; sha256 re-checked against the v3 / v4 manifests).
New evaluation documents come from a shard that no earlier pilot used: FineWeb-Edu sample/10BT 005_00000 (dev5,
confirm5, stat5, probe5, sense5 pool) and C4 en validation shard 2 (cross5).

  1. exact dedup (blake2b of normalised text) of every 005 document against ALL documents of shards 000-004 (v3 train /
     eval + v4 train / eval) and within 005; evaluation candidates must have no copy anywhere;
  2. document-level random split (seed 2026122105): dev5 1.0M, confirm5 2.0M, stat5 2.0M, probe5 3.0M valid tokens;
     the remaining eligible documents form the sense5 pool (≤ 200M tokens, used only by the Stage 32 lexical task);
  3. C4 validation shard 2 -> cross5 (1.0M tokens), exact dedup against C4 shards 0/1 and every FineWeb document hash;
  4. 13-gram near-duplicate audit of dev5 / confirm5 / stat5 / probe5 / cross5 against the whole train5 stream
     (documents with >= 50 % of their 13-grams in train5 are removed), and overlap with every v3 / v4 evaluation set.

Outputs: cache/pilot_v5/data/{dev5, confirm5, stat5, probe5, cross5, sense5}.npz; manifests/pilot_v5/data_manifest.json.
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
from v3_prep_data import BOS, EOS, EVAL_MAX, EVAL_MIN, NGRAM, OVL_MAX, ngram_hashes, norm_hash, tokenize_docs  # noqa: E402

OUT = ROOT / "cache" / "pilot_v5" / "data"
DATA3 = ROOT / "cache" / "pilot_v3" / "data"
DATA4 = ROOT / "cache" / "pilot_v4" / "data"
MAN = ROOT / "manifests" / "pilot_v5"
TOK = ROOT / "data" / "raw" / "tok_llama2_32k" / "tokenizer.json"
FW_PREV = ([ROOT / "data" / "raw" / "fineweb_edu" / f"{s}.parquet" for s in ("000_00000", "001_00000")] +
           [ROOT / "data" / "raw" / "fineweb_edu_v4" / f"{s}.parquet" for s in ("002_00000", "003_00000", "004_00000")])
FW_NEW = ROOT / "data" / "raw" / "fineweb_edu_v5" / "005_00000.parquet"
C4_PREV = [ROOT / "data" / "raw" / "c4" / "c4-validation.00000-of-00008.json.gz",
           ROOT / "data" / "raw" / "c4_v4" / "c4-validation.00001-of-00008.json.gz"]
C4_NEW = ROOT / "data" / "raw" / "c4_v5" / "c4-validation.00002-of-00008.json.gz"
HF_OID = {"005_00000.parquet": "e08d79927ecb377786572cd854817c748ceb8880878b1a0eb91abf8c85d505ea",
          "c4-validation.00002-of-00008.json.gz": "4bf6b248b0f910dcde2cdf2118d6369d8208c8f9515ec29ab73e531f380b18e2"}
SPLIT_SEED = 2026122105
TARGETS = {"dev5": 1_000_000, "confirm5": 2_000_000, "stat5": 2_000_000, "probe5": 3_000_000}
CROSS_TARGET = 1_000_000
SENSE_MAX = 200_000_000
MAN3 = json.loads((ROOT / "manifests" / "pilot_v3" / "data_manifest.json").read_text())
MAN4 = json.loads((ROOT / "manifests" / "pilot_v4" / "data_manifest.json").read_text())

_E = None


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
    ap.add_argument("--limit-docs", type=int, default=0, help="debug only")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    MAN.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tok = Tokenizer.from_file(str(TOK))
    assert tok.get_vocab_size() == 32000 and tok.token_to_id("<s>") == BOS and tok.token_to_id("</s>") == EOS
    tok_sha = sha256_file(TOK)
    assert tok_sha == MAN4["tokenizer"]["sha256"]
    man = {"tokenizer": {"file": str(TOK.relative_to(ROOT)), "sha256": tok_sha, "same_as_v3_v4": True,
                         "revision": "Llama-2 32K SentencePiece-BPE (tokenizer.json, sha256 above; unchanged since v3)"},
           "sources": {}, "rules": {"split_seed": SPLIT_SEED, "eval_doc_len": [EVAL_MIN, EVAL_MAX], "targets": TARGETS,
                                    "cross_target": CROSS_TARGET, "ngram": NGRAM, "near_dup_max_overlap": OVL_MAX,
                                    "sense5_max_tokens": SENSE_MAX,
                                    "dedup": "blake2b-128 of lower-cased, whitespace-collapsed text; a 005 document is "
                                             "dropped if its hash occurs in shards 000-004 (every v3 / v4 document) or "
                                             "earlier in 005; evaluation candidates must have no copy anywhere"}}
    # ---------------------------------------------------------------- train5 = train4, unchanged
    tr3, tr4e = DATA3 / "train3.u16", DATA4 / "train4_ext.u16"
    s3, s4 = sha256_file(tr3), sha256_file(tr4e)
    assert s3 == MAN3["sets"]["train3"]["sha256"] and s4 == MAN4["sets"]["train4_ext"]["sha256"]
    man["train5"] = {"composition": [str(tr3.relative_to(ROOT)), str(tr4e.relative_to(ROOT))],
                     "sha256": {"train3.u16": s3, "train4_ext.u16": s4}, "identical_to_train4": True,
                     "n_tokens": MAN4["sets"]["train4"]["n_tokens"],
                     "steps_per_epoch_65536": MAN4["sets"]["train4"]["steps_per_epoch_65536"]}
    print("train5 = train4 verified", flush=True)
    # ---------------------------------------------------------------- hashes of every earlier FineWeb document
    prev_hash = set()
    for f in FW_PREV:
        pf = pq.ParquetFile(f)
        for rb in pf.iter_batches(batch_size=args.batch, columns=["text"]):
            for x in rb.column("text").to_pylist():
                prev_hash.add(norm_hash(x))
        print(f"hashed {f.name} ({time.time() - t0:.0f}s)", flush=True)
    man["prev_shards_unique_hashes"] = len(prev_hash)
    # ---------------------------------------------------------------- tokenize shard 005
    sha = sha256_file(FW_NEW)
    assert sha == HF_OID[FW_NEW.name], sha
    man["sources"][FW_NEW.name] = {"sha256": sha, "hf_lfs_oid": HF_OID[FW_NEW.name], "sha256_matches_hf": True,
                                   "dataset": "HuggingFaceFW/fineweb-edu sample/10BT (shard 005, new in v5)",
                                   "bytes": FW_NEW.stat().st_size}
    docs, hashes, ids = [], [], []
    pf = pq.ParquetFile(FW_NEW)
    for rb in pf.iter_batches(batch_size=args.batch, columns=["text", "id"]):
        texts = rb.column("text").to_pylist()
        docs.extend(tokenize_docs(tok, texts))
        hashes.extend(norm_hash(x) for x in texts)
        ids.extend(rb.column("id").to_pylist())
        if args.limit_docs and len(docs) >= args.limit_docs:
            break
    N = len(docs)
    lens = np.array([len(a) for a in docs])
    man["sources"][FW_NEW.name]["n_docs"] = N
    print(f"005: {N} docs, {int(lens.sum()):,} tokens ({time.time() - t0:.0f}s)", flush=True)
    seen, count = set(), {}
    dup_prev, dup_new = np.zeros(N, bool), np.zeros(N, bool)
    for i, h in enumerate(hashes):
        count[h] = count.get(h, 0) + 1
        if h in prev_hash:
            dup_prev[i] = True
        elif h in seen:
            dup_new[i] = True
        else:
            seen.add(h)
    dup = dup_prev | dup_new
    multi = np.array([count[h] > 1 or h in prev_hash for h in hashes])
    man["dedup"] = {"n_docs_005": int(N), "dropped_dup_of_earlier_shard_doc": int(dup_prev.sum()),
                    "dropped_dup_within_005": int(dup_new.sum()), "n_docs_with_copies": int(multi.sum())}
    print("dedup", man["dedup"], flush=True)
    # ---------------------------------------------------------------- split
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(N)
    eligible = ~dup & ~multi & (lens >= EVAL_MIN) & (lens <= EVAL_MAX)
    cursor, sel = 0, {}
    for name, target in TARGETS.items():
        got, chosen = 0, []
        while got < target:
            i = perm[cursor]
            cursor += 1
            if not eligible[i]:
                continue
            chosen.append(int(i))
            got += lens[i] - 1
        sel[name] = np.asarray(chosen)
    used = set(int(i) for v in sel.values() for i in v)
    sense_idx, got = [], 0
    for i in perm[cursor:]:
        if got >= SENSE_MAX:
            break
        if eligible[i] and int(i) not in used:
            sense_idx.append(int(i))
            got += lens[i] - 1
    # ---------------------------------------------------------------- C4 validation shard 2 -> cross5
    sha_c4 = sha256_file(C4_NEW)
    assert sha_c4 == HF_OID[C4_NEW.name], sha_c4
    c4_prev = set()
    for f in C4_PREV:
        with gzip.open(f, "rt") as fh:
            for line in fh:
                c4_prev.add(norm_hash(json.loads(line)["text"]))
    c4_docs = []
    with gzip.open(C4_NEW, "rt") as fh:
        for line in fh:
            c4_docs.append(json.loads(line)["text"])
    man["sources"][C4_NEW.name] = {"sha256": sha_c4, "hf_lfs_oid": HF_OID[C4_NEW.name], "sha256_matches_hf": True,
                                   "dataset": "allenai/c4 en validation shard 2 (cross3: shard 0, cross4: shard 1)",
                                   "n_docs": len(c4_docs)}
    c4_perm = np.random.default_rng(SPLIT_SEED + 1).permutation(len(c4_docs))
    fw_hash = prev_hash | seen
    c4_cand, got, c4_skip = [], 0, 0
    for i in c4_perm:
        if got >= 1.4 * CROSS_TARGET:
            break
        hh = norm_hash(c4_docs[i])
        if hh in fw_hash or hh in c4_prev:
            c4_skip += 1
            continue
        a = tokenize_docs(tok, [c4_docs[i]])[0]
        if EVAL_MIN <= len(a) <= EVAL_MAX:
            c4_cand.append((int(i), a))
            got += len(a) - 1
    man["c4_exact_dup_skipped"] = c4_skip
    # ---------------------------------------------------------------- 13-gram audit against the whole train5 stream
    eval_docs = {name: [docs[i] for i in sel[name]] for name in sel}
    eval_docs["cross5"] = [a for _, a in c4_cand]
    per_doc_h = {name: [np.unique(ngram_hashes(a)) for a in dl] for name, dl in eval_docs.items()}
    E = np.unique(np.concatenate([h for v in per_doc_h.values() for h in v]))
    _E = E
    found = np.zeros(len(E), bool)
    CH = 32_000_000
    import multiprocessing as mp
    tasks = []
    for src in (tr3, tr4e):
        n = len(np.memmap(src, dtype=np.uint16, mode="r"))
        tasks += [(str(src), s, min(n, s + CH)) for s in range(0, n, CH)]
    nproc = max(1, min(16, int(os.environ.get("SLURM_CPUS_PER_TASK", "8")) // 2))
    with mp.get_context("fork").Pool(nproc) as pool:
        for i, idx in enumerate(pool.imap_unordered(_scan_chunk, tasks)):
            found[idx] = True
            if (i + 1) % 20 == 0:
                print(f"  13-gram scan {i + 1}/{len(tasks)} chunks ({time.time() - t0:.0f}s)", flush=True)
    overlap, keep = {}, {}
    for name, hs in per_doc_h.items():
        frac = np.array([found[np.searchsorted(E, h)].mean() if len(h) else 0.0 for h in hs])
        overlap[name] = frac
        keep[name] = frac < OVL_MAX
    old_sets = {}
    for d, names in ((DATA3, ("dev3", "confirm3", "stat3", "cross3")), (DATA4, ("dev4", "confirm4", "stat4", "cross4"))):
        for n_ in names:
            z = np.load(d / f"{n_}.npz")
            t_, o_ = z["tokens"], z["offsets"]
            old_sets[n_] = np.unique(np.concatenate([ngram_hashes(t_[o_[j]:o_[j + 1]]) for j in range(len(o_) - 1)]))
    sets = {name: np.unique(np.concatenate(hs)) for name, hs in per_doc_h.items()}
    cross = {}
    names = list(sets)
    for ai, a in enumerate(names):
        for b in names[ai + 1:]:
            cross[f"{a}|{b}"] = float(np.isin(sets[a], sets[b]).mean())
        for n_, s_ in old_sets.items():
            cross[f"{a}|{n_}"] = float(np.isin(sets[a], s_).mean())
    man["overlap"] = {name: {"mean_13gram_frac_in_train5": float(v.mean()), "max": float(v.max()),
                             "n_ge_0.5_removed": int((v >= OVL_MAX).sum()), "n_ge_0.2": int((v >= 0.2).sum())}
                      for name, v in overlap.items()}
    man["overlap"]["between_eval_sets_13gram_frac"] = cross
    print("overlap", json.dumps(man["overlap"], indent=1), flush=True)
    # ---------------------------------------------------------------- write
    man["sets"] = {}

    def write_set(name, dl, doc_ids, extra=None):
        toks = np.concatenate(dl).astype(np.uint16)
        o = np.concatenate([[0], np.cumsum([len(a) for a in dl])]).astype(np.int64)
        path = OUT / f"{name}.npz"
        np.savez(path, tokens=toks, offsets=o, doc_ids=np.asarray(doc_ids))
        man["sets"][name] = {"file": str(path.relative_to(ROOT)), "sha256": sha256_file(path), "n_docs": len(dl),
                             "n_tokens_incl_bos": int(o[-1]), "n_valid_tokens": int(o[-1] - len(dl)),
                             "doc_ids_sha256": hashlib.sha256("\n".join(map(str, doc_ids)).encode()).hexdigest(),
                             **(extra or {})}

    for name in TARGETS:
        idx = sel[name][keep[name]]
        write_set(name, [docs[i] for i in idx], [ids[i] for i in idx],
                  {"removed_near_dup": int((~keep[name]).sum()), "source": "fineweb-edu sample/10BT 005 (new in v5)"})
    cdocs, cids, got = [], [], 0
    for (i, a), k in zip(c4_cand, keep["cross5"]):
        if not k:
            continue
        if got >= CROSS_TARGET:
            break
        cdocs.append(a)
        cids.append(f"c4val2-{i}")
        got += len(a) - 1
    write_set("cross5", cdocs, cids, {"removed_near_dup": int((~keep["cross5"]).sum()), "source": C4_NEW.name})
    write_set("sense5", [docs[i] for i in sense_idx], [ids[i] for i in sense_idx],
              {"source": "fineweb-edu 005, eligible documents not in any other v5 set (no 13-gram audit; Stage 32 only)"})
    man["elapsed_s"] = time.time() - t0
    (MAN / "data_manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man["sets"], indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
