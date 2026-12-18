"""Build every LM split and multiple-choice task with disjoint documents; write manifests/data_manifest.json.

Run as a Slurm CPU job:  scripts/slurm/submit.sh --cpu --name prep --time 00:30:00 -- scripts/prep_data.py
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank import data as D  # noqa: E402
from looprank.common import DATA, MANIFESTS, ROOT, env_record, seed_for, sha256_file, sha256_json, write_json  # noqa: E402
from looprank.model_io import MODEL_REVISIONS, load_tokenizer  # noqa: E402

N_CALIB, N_EARLY, N_C4 = 256, 32, {"c4_calib": 192, "c4_dev": 64, "c4_confirm": 128}


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer("ByteDance/Ouro-1.4B")
    bos = tok.bos_token_id
    pad = tok.eos_token_id
    man = {"tokenizer": {"model": "ByteDance/Ouro-1.4B", "revision": MODEL_REVISIONS["ByteDance/Ouro-1.4B"],
                         "bos_id": bos, "pad_id": pad, "class": type(tok).__name__},
           "seq_len": D.SEQ_LEN, "sets": {}, "mc": {}, "env": env_record()}
    sets = {}

    # ---------------- WikiText-103 train: calibration A and early-stop E (disjoint random articles)
    train = D.wikitext_articles("train")
    rng = np.random.default_rng(seed_for("data", "wikitext-train-sample"))
    perm = rng.permutation(len(train))
    picked = []
    for i in perm:
        t, txt = train[i]
        ids = tok.encode(txt)
        if len(ids) >= D.SEQ_LEN - 1:
            picked.append((f"wt103-train-{i:05d}", ids))
        if len(picked) >= N_CALIB + N_EARLY:
            break
    A = [s for d, ids in picked[:N_CALIB] for s in D.chunk_sequences(d, ids, bos, 1)]
    E = [s for d, ids in picked[N_CALIB:] for s in D.chunk_sequences(d, ids, bos, 1)]
    sets["wt_calib"] = (A, "WikiText-103-raw-v1 train: random articles with >=511 tokens (seed_for('data','wikitext-train-sample')), first chunk")
    sets["wt_early"] = (E, "WikiText-103 train: next 32 articles of the same permutation (disjoint from wt_calib), first chunk")

    # ---------------- validation (development B) and test (confirmation C)
    val = D.wikitext_articles("validation")
    test = D.wikitext_articles("test")
    B = [s for i, (t, txt) in enumerate(val) for s in D.chunk_sequences(f"wt103-val-{i:03d}", tok.encode(txt), bos, 1, 16)]
    C = [s for i, (t, txt) in enumerate(test) for s in D.chunk_sequences(f"wt103-test-{i:03d}", tok.encode(txt), bos, 2, 16)]
    sets["wt_dev"] = (B, "WikiText-103 validation: every article, first chunk (>=16 tokens)")
    sets["wt_confirm"] = (C, "WikiText-103 test: every article, first two non-overlapping chunks (>=16 tokens)")

    # ---------------- C4 validation shard 0
    c4p = ROOT / D.C4_FILE
    assert sha256_file(c4p) == D.C4_SHA256, "C4 raw file hash mismatch"
    docs = D.c4_documents(c4p)
    rng = np.random.default_rng(seed_for("data", "c4-sample"))
    perm = rng.permutation(len(docs))
    need = sum(N_C4.values())
    c4sel = []
    for i in perm:
        did, txt = docs[i]
        ids = tok.encode(txt)
        if len(ids) >= 256:
            c4sel.append((did, ids))
        if len(c4sel) >= need:
            break
    o = 0
    for name, n in N_C4.items():
        sets[name] = ([s for d, ids in c4sel[o:o + n] for s in D.chunk_sequences(d, ids, bos, 1)],
                      f"C4 en validation shard 00000: random docs with >=256 tokens (seed_for('data','c4-sample')), "
                      f"positions {o}..{o + n - 1} of the permutation, first chunk")
        o += n

    # ---------------- disjointness
    docsets = {k: {d for d, _, _ in v[0]} for k, v in sets.items()}
    ks = list(docsets)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            assert not (docsets[ks[i]] & docsets[ks[j]]), (ks[i], ks[j])

    for name, (seqs, rule) in sets.items():
        ss = D.to_seqset(name, seqs, pad)
        path = DATA / f"{name}.npz"
        ss.save(path)
        man["sets"][name] = {"rule": rule, "n_seqs": len(seqs), "n_docs": len(docsets[name]),
                             "n_valid_tokens": ss.n_valid_tokens, "mean_len": float(ss.lengths.mean()),
                             "file": str(path.relative_to(ROOT)), "sha256": sha256_file(path),
                             "doc_ids_sha256": sha256_json(sorted(docsets[name]))}
        print(name, man["sets"][name]["n_seqs"], man["sets"][name]["n_docs"], man["sets"][name]["n_valid_tokens"])

    # ---------------- multiple choice
    for task, fn in (("hellaswag", D.hellaswag_items), ("piqa", D.piqa_items), ("arc_easy", D.arc_easy_items)):
        items = fn()
        enc_bad = 0
        out = []
        for it in items:
            enc = D.encode_mc(tok, it, bos)
            enc_bad += sum(not e["prefix_ok"] for e in enc)
            out.append({**it, "enc": [{k: e[k] for k in ("ids", "cont_start", "cont_len", "char_len")} for e in enc]})
        path = DATA / f"mc_{task}.jsonl.gz"
        with gzip.open(path, "wt") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
        n_tok = sum(len(e["ids"]) for r in out for e in r["enc"])
        man["mc"][task] = {"n_items": len(out), "n_choices_total": sum(len(r["enc"]) for r in out),
                           "n_tokens_total": n_tok, "context_prefix_mismatch": enc_bad,
                           "file": str(path.relative_to(ROOT)), "sha256": sha256_file(path),
                           "source": {"hellaswag": str(D.HELLASWAG_VAL), "piqa": str(D.PIQA_DIR),
                                      "arc_easy": str(D.ARC_EASY_TEST)}[task]}
        print(task, man["mc"][task])
    man["sources"] = {"wikitext": str(D.WIKITEXT_DIR), "c4": {"file": D.C4_FILE, "sha256": D.C4_SHA256,
                      "url": "https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-validation.00000-of-00008.json.gz"}}
    write_json(MANIFESTS / "data_manifest.json", man)


if __name__ == "__main__":
    main()
