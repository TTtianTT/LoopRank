"""Pilot v2 data (CPU): fresh, document-disjoint splits never used in Pilot v1, plus de-duplication / overlap audit.

  scripts/slurm/submit_v2.sh --cpu --name prep --time 01:00:00 -- scripts/v2_prep.py

WikiText-103 train articles not used by v1 (v1 used wt_calib_big ⊇ wt_calib, and wt_early) -> new permutation ->
articles with >= 511 tokens -> dev2 (192) / es2 (64) / confirm2 (384) / train2 (rest). C4 validation shard 0 documents
not used by v1 -> cross2 (384, >= 256 tokens). Fresh downstream items from splits v1 never touched (HellaSwag train,
PIQA train, ARC-Easy train+validation). Exact-text de-duplication, document-id disjointness, exact-sequence and
13-gram overlap against every v1 set are written to manifests/data_manifest_v2.json (see PILOT_V2_PLAN.md §2).
"""
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank import data as D  # noqa: E402
from looprank.common import DATA, MANIFESTS, ROOT, env_record, seed_for, sha256_file, sha256_json, write_json  # noqa: E402
from looprank.model_io import MODEL_REVISIONS, load_tokenizer  # noqa: E402

N = {"dev2": 192, "es2": 64, "confirm2": 384}
N_CROSS = 384
N_TRAIN_MAX = 24576
MC_N = {"hellaswag": 3000, "piqa": 2000}
NGRAM = 13
V1_SETS = ["wt_calib", "wt_calib_big", "wt_early", "wt_dev", "wt_confirm", "c4_calib", "c4_dev", "c4_confirm"]


def norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()


def ngram_hashes(ss: D.SeqSet, n=NGRAM):
    """uint64 rolling hashes of every n-gram of real (non-pad, non-BOS) tokens, per sequence."""
    out = []
    mult = np.uint64(1000003)
    for i in range(len(ss.lengths)):
        t = ss.ids[i, 1:ss.lengths[i]].astype(np.uint64)
        if len(t) < n:
            out.append(np.zeros(0, np.uint64))
            continue
        h = np.zeros(len(t) - n + 1, np.uint64)
        with np.errstate(over="ignore"):
            for j in range(n):
                h = h * mult + t[j:len(t) - n + 1 + j] + np.uint64(1)
        out.append(h)
    return out


_REF = {}


def overlap(eval_ss, ref_ss):
    """Fraction of eval n-grams present in ref (token-weighted) and share of eval sequences with any / >=50% overlap.
    One sorted lookup for all eval n-grams; reference n-gram sets are cached per object."""
    ev = ngram_hashes(eval_ss)
    if id(ref_ss) not in _REF:       # every reference set object lives for the whole run (held in allref)
        _REF[id(ref_ss)] = np.unique(np.concatenate(ngram_hashes(ref_ss)))
    ref = _REF[id(ref_ss)]
    flat = np.concatenate(ev)
    pos = np.searchsorted(ref, flat).clip(max=len(ref) - 1)
    hit_flat = ref[pos] == flat
    hit = np.split(hit_flat, np.cumsum([len(h) for h in ev])[:-1])
    tot = sum(len(h) for h in ev)
    frac = sum(int(x.sum()) for x in hit) / max(tot, 1)
    any_ = float(np.mean([x.any() for x in hit if len(x)]))
    half = float(np.mean([x.mean() >= 0.5 for x in hit if len(x)]))
    return {"ngram_frac": frac, "seq_any": any_, "seq_ge50pct": half}


def seq_hashes(ss):
    return {hashlib.sha256(ss.ids[i, :ss.lengths[i]].tobytes()).hexdigest() for i in range(len(ss.lengths))}


def main():
    t0 = time.time()
    tok = load_tokenizer("ByteDance/Ouro-1.4B")
    bos, pad = tok.bos_token_id, tok.eos_token_id
    man = {"tokenizer": {"model": "ByteDance/Ouro-1.4B", "revision": MODEL_REVISIONS["ByteDance/Ouro-1.4B"], "bos_id": bos,
                         "pad_id": pad}, "seq_len": D.SEQ_LEN, "sets": {}, "mc": {}, "dedup": {}, "overlap": {},
           "env": env_record()}
    v1 = {n: D.SeqSet.load(DATA / f"{n}.npz") for n in V1_SETS}
    v1_docs = set().union(*[set(v1[n].doc.tolist()) for n in V1_SETS])

    # ------------------------------------------------------------------ WikiText-103
    train = D.wikitext_articles("train")
    val = D.wikitext_articles("validation")
    test = D.wikitext_articles("test")
    v1_text_hash = {norm_hash(t) for _, t in val + test}
    seen, dup_exact, dup_v1 = {}, 0, 0
    cand = []
    for i, (title, txt) in enumerate(train):
        did = f"wt103-train-{i:05d}"
        h = norm_hash(txt)
        if did in v1_docs:
            v1_text_hash.add(h)
    for i, (title, txt) in enumerate(train):
        did = f"wt103-train-{i:05d}"
        h = norm_hash(txt)
        if did in v1_docs:
            continue
        if h in seen:
            dup_exact += 1
            continue
        if h in v1_text_hash:
            dup_v1 += 1
            continue
        seen[h] = did
        cand.append((did, txt))
    man["dedup"]["wikitext_train"] = {"n_articles": len(train), "v1_used": sum(d in v1_docs for d in
                                       (f"wt103-train-{i:05d}" for i in range(len(train)))),
                                      "exact_duplicate_dropped": dup_exact, "duplicate_of_v1_text_dropped": dup_v1,
                                      "candidates": len(cand)}
    print("wikitext candidates", man["dedup"]["wikitext_train"], time.time() - t0, flush=True)
    rng = np.random.default_rng(seed_for("data-v2", "wt-train"))
    perm = rng.permutation(len(cand))
    texts = [cand[i][1] for i in perm]
    enc = []
    for b in range(0, len(texts), 512):
        enc += tok(texts[b:b + 512])["input_ids"]
    qual = [(cand[perm[j]][0], ids) for j, ids in enumerate(enc) if len(ids) >= D.SEQ_LEN - 1]
    man["dedup"]["wikitext_train"]["qualifying_ge511"] = len(qual)
    print("qualifying", len(qual), time.time() - t0, flush=True)
    sets = {}
    o = 0
    for name in ("dev2", "es2", "confirm2"):
        sets[name] = ([s for d, ids in qual[o:o + N[name]] for s in D.chunk_sequences(d, ids, bos, 1)],
                      f"WikiText-103 train articles unused by v1 (dedup), >=511 tokens, v2 permutation positions {o}..{o + N[name] - 1}, first chunk")
        o += N[name]
    ntr = min(N_TRAIN_MAX, len(qual) - o)
    sets["train2"] = ([s for d, ids in qual[o:o + ntr] for s in D.chunk_sequences(d, ids, bos, 1)],
                      f"WikiText-103 train articles unused by v1 (dedup), >=511 tokens, v2 permutation positions {o}..{o + ntr - 1}, first chunk")

    # ------------------------------------------------------------------ C4 cross2
    c4p = ROOT / D.C4_FILE
    assert sha256_file(c4p) == D.C4_SHA256
    docs = D.c4_documents(c4p)
    c4_v1_hash = {norm_hash(t) for d, t in docs if d in v1_docs}
    rng = np.random.default_rng(seed_for("data-v2", "c4"))
    perm = rng.permutation(len(docs))
    c4sel, c4seen, c4dup = [], set(), 0
    for i in perm:
        did, txt = docs[i]
        if did in v1_docs:
            continue
        h = norm_hash(txt)
        if h in c4seen or h in c4_v1_hash:
            c4dup += 1
            continue
        c4seen.add(h)
        ids = tok.encode(txt)
        if len(ids) >= 256:
            c4sel.append((did, ids))
        if len(c4sel) >= N_CROSS:
            break
    sets["cross2"] = ([s for d, ids in c4sel for s in D.chunk_sequences(d, ids, bos, 1)],
                      "C4 en validation shard 00000 docs unused by v1 (dedup), >=256 tokens, v2 permutation, first chunk")
    man["dedup"]["c4"] = {"n_docs_shard": len(docs), "duplicates_skipped": c4dup}

    # ------------------------------------------------------------------ disjointness, save
    docsets = {k: {d for d, _, _ in v[0]} for k, v in sets.items()}
    for a in docsets:
        assert not (docsets[a] & v1_docs), a
        for b in docsets:
            if a < b:
                assert not (docsets[a] & docsets[b]), (a, b)
    v2 = {}
    for name, (seqs, rule) in sets.items():
        ss = D.to_seqset(name, seqs, pad)
        path = DATA / f"{name}.npz"
        if path.exists():         # re-run: never rewrite a split other jobs may be reading; verify determinism instead
            old = D.SeqSet.load(path)
            assert (np.array_equal(old.ids, ss.ids) and np.array_equal(old.lengths, ss.lengths)
                    and np.array_equal(old.doc, ss.doc.astype("U")) and np.array_equal(old.chunk, ss.chunk)), name
        else:
            ss.save(path)
        v2[name] = ss
        man["sets"][name] = {"rule": rule, "n_seqs": len(seqs), "n_docs": len(docsets[name]),
                             "n_valid_tokens": ss.n_valid_tokens, "mean_len": float(ss.lengths.mean()),
                             "file": str(path.relative_to(ROOT)), "sha256": sha256_file(path),
                             "doc_ids_sha256": sha256_json(sorted(docsets[name]))}
        print(name, man["sets"][name]["n_seqs"], man["sets"][name]["n_valid_tokens"], flush=True)

    # ------------------------------------------------------------------ exact sequence + 13-gram overlap
    hashes = {**{n: seq_hashes(s) for n, s in v1.items()}, **{n: seq_hashes(s) for n, s in v2.items()}}
    allref = {**v1, **v2}
    for ev in ("dev2", "es2", "confirm2", "cross2"):
        man["overlap"][ev] = {}
        for ref in allref:
            if ref == ev:
                continue
            rec = {"exact_seq_dup": len(hashes[ev] & hashes[ref])}
            rec.update(overlap(v2[ev], allref[ref]))
            man["overlap"][ev][ref] = rec
        print("overlap", ev, {k: round(v["ngram_frac"], 5) for k, v in man["overlap"][ev].items()}, flush=True)

    # ------------------------------------------------------------------ fresh downstream items
    v1_ctx = {"hellaswag": {it["context"] + "||" + "|".join(it["choices"]) for it in D.hellaswag_items()},
              "piqa": {it["context"] + "||" + "|".join(it["choices"]) for it in D.piqa_items("dev")},
              "arc_easy": {it["context"] + "||" + "|".join(it["choices"]) for it in D.arc_easy_items()}}
    v1_ctx_only = {k: {x.split("||")[0] for x in v} for k, v in v1_ctx.items()}
    fresh = {"hellaswag": D.hellaswag_items(D.HELLASWAG_TRAIN), "piqa": D.piqa_items("train"),
             "arc_easy": D.arc_easy_items(D.ARC_EASY_TRAIN) + D.arc_easy_items(D.ARC_EASY_VAL)}
    for task, items in fresh.items():
        n_all = len(items)
        key = [it["context"] + "||" + "|".join(it["choices"]) for it in items]
        dup_item = sum(k in v1_ctx[task] for k in key)
        dup_ctx = sum(it["context"] in v1_ctx_only[task] for it in items)
        keep = [it for it, k in zip(items, key) if k not in v1_ctx[task]]
        if task in MC_N:
            rng = np.random.default_rng(seed_for("data-v2", "mc", task))
            sel = np.sort(rng.choice(len(keep), MC_N[task], replace=False))
            keep = [keep[i] for i in sel]
        out, bad = [], 0
        for k, it in enumerate(keep):
            it = dict(it)
            it["id"] = f"{task}2-{k:05d}"
            enc_ = D.encode_mc(tok, it, bos)
            bad += sum(not e["prefix_ok"] for e in enc_)
            out.append({**it, "enc": [{kk: e[kk] for kk in ("ids", "cont_start", "cont_len", "char_len")} for e in enc_]})
        path = DATA / f"mc2_{task}.jsonl.gz"
        with gzip.open(path, "wt") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
        man["mc"][task] = {"n_items": len(out), "source_items": n_all, "identical_item_in_v1_dropped": dup_item,
                           "same_context_as_v1_item": dup_ctx, "context_prefix_mismatch": bad,
                           "n_choices_total": sum(len(r["enc"]) for r in out),
                           "n_tokens_total": sum(len(e["ids"]) for r in out for e in r["enc"]),
                           "file": str(path.relative_to(ROOT)), "sha256": sha256_file(path),
                           "source": {"hellaswag": str(D.HELLASWAG_TRAIN), "piqa": str(D.PIQA_DIR / "train.jsonl"),
                                      "arc_easy": f"{D.ARC_EASY_TRAIN} + {D.ARC_EASY_VAL}"}[task]}
        print("mc", task, man["mc"][task], flush=True)
    man["elapsed_s"] = time.time() - t0
    write_json(MANIFESTS / "data_manifest_v2.json", man)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
