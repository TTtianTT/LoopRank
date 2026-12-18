"""Stage 6 data (CPU): the SAME WikiText documents as wt_calib / wt_dev / wt_confirm, re-tokenised with the
Qwen2.5 tokenizer (Qwen has no BOS token; <|endoftext|> is prepended as the start token, as for the Ouro BOS).
  scripts/slurm/submit.sh --cpu --name prep-qwen --time 00:20:00 -- scripts/prep_qwen.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank import data as D  # noqa: E402
from looprank.common import DATA, MANIFESTS, env_record, sha256_file, sha256_json, write_json  # noqa: E402
from looprank.model_io import MODEL_REVISIONS, load_tokenizer  # noqa: E402

QWEN = "Qwen/Qwen2.5-1.5B"
SPEC = {"wt_calib": ("train", 1, 1), "wt_dev": ("validation", 1, 16), "wt_confirm": ("test", 2, 16)}


def main():
    tok = load_tokenizer(QWEN)
    start = tok.convert_tokens_to_ids("<|endoftext|>")
    pad = start
    man = {"tokenizer": {"model": QWEN, "revision": MODEL_REVISIONS[QWEN], "start_id": start, "pad_id": pad,
                         "bos_token": tok.bos_token}, "sets": {}, "env": env_record()}
    for name, (split, max_chunks, min_tok) in SPEC.items():
        ref = D.SeqSet.load(DATA / f"{name}.npz")
        want = sorted(set(ref.doc.tolist()))
        arts = D.wikitext_articles(split)
        seqs = []
        for did in want:
            i = int(did.rsplit("-", 1)[1])
            seqs += D.chunk_sequences(did, tok.encode(arts[i][1]), start, max_chunks, min_tok)
        ss = D.to_seqset(f"qwen_{name}", seqs, pad)
        path = DATA / f"qwen_{name}.npz"
        ss.save(path)
        man["sets"][f"qwen_{name}"] = {"same_docs_as": name, "n_seqs": len(seqs), "n_docs": len(set(ss.doc.tolist())),
                                       "n_valid_tokens": ss.n_valid_tokens, "sha256": sha256_file(path),
                                       "doc_ids_sha256": sha256_json(sorted(set(ss.doc.tolist())))}
        assert set(ss.doc.tolist()) == set(want)
        print(name, man["sets"][f"qwen_{name}"])
    write_json(MANIFESTS / "data_manifest_qwen.json", man)


if __name__ == "__main__":
    main()
