"""Exploratory data-scaling split (CPU): wt_calib_big = wt_calib (256 docs) + the next 1792 qualifying articles of the
SAME WikiText-103 train permutation after wt_early (positions >= 288), first 511-token chunk each. Disjoint from
wt_early / wt_dev / wt_confirm by construction (checked). Used only to train learned projectors (amendment in plan §12).
  scripts/slurm/submit.sh --cpu --name prep-big --time 00:30:00 -- scripts/prep_calib_big.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank import data as D  # noqa: E402
from looprank.common import DATA, MANIFESTS, seed_for, sha256_file, sha256_json, write_json  # noqa: E402
from looprank.model_io import load_tokenizer  # noqa: E402

N_CALIB, N_EARLY, N_EXTRA = 256, 32, 1792


def main():
    tok = load_tokenizer("ByteDance/Ouro-1.4B")
    bos, pad = tok.bos_token_id, tok.eos_token_id
    train = D.wikitext_articles("train")
    rng = np.random.default_rng(seed_for("data", "wikitext-train-sample"))     # same permutation as prep_data.py
    perm = rng.permutation(len(train))
    picked = []
    for i in perm:
        ids = tok.encode(train[i][1])
        if len(ids) >= D.SEQ_LEN - 1:
            picked.append((f"wt103-train-{i:05d}", ids))
        if len(picked) >= N_CALIB + N_EARLY + N_EXTRA:
            break
    calib = D.SeqSet.load(DATA / "wt_calib.npz")
    early = D.SeqSet.load(DATA / "wt_early.npz")
    assert [d for d, _ in picked[:N_CALIB]] == list(calib.doc), "permutation does not reproduce wt_calib"
    assert [d for d, _ in picked[N_CALIB:N_CALIB + N_EARLY]] == list(early.doc), "permutation does not reproduce wt_early"
    sel = picked[:N_CALIB] + picked[N_CALIB + N_EARLY:]
    seqs = [s for d, ids in sel for s in D.chunk_sequences(d, ids, bos, 1)]
    ss = D.to_seqset("wt_calib_big", seqs, pad)
    path = DATA / "wt_calib_big.npz"
    ss.save(path)
    docs = set(ss.doc.tolist())
    for other in ("wt_early", "wt_dev", "wt_confirm"):
        assert not (docs & set(D.SeqSet.load(DATA / f"{other}.npz").doc.tolist())), other
    rec = {"rule": "wt_calib + next 1792 qualifying articles after wt_early in the same permutation", "n_seqs": len(seqs),
           "n_docs": len(docs), "n_valid_tokens": ss.n_valid_tokens, "sha256": sha256_file(path),
           "doc_ids_sha256": sha256_json(sorted(docs))}
    write_json(MANIFESTS / "data_manifest_calib_big.json", rec)
    print(rec)


if __name__ == "__main__":
    main()
