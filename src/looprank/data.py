"""Corpus construction (WikiText-103, C4) and multiple-choice tasks (HellaSwag, PIQA, ARC-Easy).

Every split uses distinct source documents. Sequences are [BOS] + up to 511 document tokens; the BOS token is
input-only (its own position predicts the first document token).
"""
from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HF = Path("/dataset1/zailong/cache/huggingface/hub")
WIKITEXT_DIR = HF / "datasets--Salesforce--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1"
C4_FILE = "data/raw/c4/c4-validation.00000-of-00008.json.gz"
C4_SHA256 = "1f25b6af12da84115301d4ee93ea5246c8fea5bb4a2008472794d95b917cc97f"
PSFT = Path("/dataset1/zailong/cache/peft-sft-lab/huggingface/datasets")
HELLASWAG_VAL = PSFT / "Rowan___hellaswag/default/0.0.0/218ec52e09a7e7462a5400043bb9a69a41d06b76/hellaswag-validation.arrow"
ARC_EASY_TEST = PSFT / "allenai___ai2_arc/ARC-Easy/0.0.0/210d026faf9955653af8916fad021475a3f00453/ai2_arc-test.arrow"
PIQA_DIR = PSFT / "downloads/extracted/fa7862e2793861061aee23a41f80718591fb8a92bb11fee23ac215b832a5f5e9/physicaliqa-train-dev"
SEQ_LEN = 512


# ----------------------------------------------------------------------------------------------- WikiText
_TITLE = re.compile(r"^ = [^=].* = \n?$")


def wikitext_detokenizer(string: str) -> str:
    """lm-evaluation-harness ``wikitext_detokenizer`` (EleutherAI, MIT licence), verbatim logic."""
    string = string.replace("s '", "s'")
    string = re.sub(r"/' [0-9]/", r"/'[0-9]/", string)
    string = string.replace(" @-@ ", "-")
    string = string.replace(" @,@ ", ",")
    string = string.replace(" @.@ ", ".")
    string = string.replace(" : ", ": ")
    string = string.replace(" ; ", "; ")
    string = string.replace(" . ", ". ")
    string = string.replace(" ! ", "! ")
    string = string.replace(" ? ", "? ")
    string = string.replace(" , ", ", ")
    string = re.sub(r"\(\s*([^\)]*?)\s*\)", r"(\1)", string)
    string = re.sub(r"\[\s*([^\]]*?)\s*\]", r"[\1]", string)
    string = re.sub(r"{\s*([^}]*?)\s*}", r"{\1}", string)
    string = re.sub(r"\"\s*([^\"]*?)\s*\"", r'"\1"', string)
    string = re.sub(r"'\s*([^']*?)\s*'", r"'\1'", string)
    string = string.replace("= = = =", "====")
    string = string.replace("= = =", "===")
    string = string.replace("= =", "==")
    string = string.replace(" " + chr(176) + " ", chr(176))
    string = string.replace(" \n", "\n")
    string = string.replace("\n ", "\n")
    string = string.replace(" N ", " 1 ")
    string = string.replace(" 's", "'s")
    return string


def wikitext_articles(split: str):
    """List of (title, detokenized_text) for a WikiText-103-raw split; articles split at top-level titles."""
    import pandas as pd

    files = sorted(WIKITEXT_DIR.glob(f"{split}-*.parquet"))
    lines = pd.concat([pd.read_parquet(f) for f in files])["text"].tolist()
    arts, cur, title = [], [], None
    for ln in lines:
        if _TITLE.match(ln):
            if title is not None:
                arts.append((title, "".join(cur)))
            title, cur = ln.strip().strip("=").strip(), [ln]
        elif title is not None:
            cur.append(ln)
    if title is not None:
        arts.append((title, "".join(cur)))
    return [(t, wikitext_detokenizer(x).strip()) for t, x in arts]


def c4_documents(path):
    out = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            out.append((f"c4val0-{i:06d}", r["text"]))
    return out


# ----------------------------------------------------------------------------------------------- sequences
@dataclass
class SeqSet:
    name: str
    ids: np.ndarray        # [N, SEQ_LEN] int32, right-padded with pad_id
    lengths: np.ndarray    # [N] incl. BOS
    doc: np.ndarray        # [N] str document id (bootstrap cluster)
    chunk: np.ndarray      # [N] chunk index within document

    def save(self, path):
        np.savez(path, ids=self.ids, lengths=self.lengths, doc=self.doc.astype("U"), chunk=self.chunk, name=self.name)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        return cls(str(z["name"]), z["ids"], z["lengths"], z["doc"], z["chunk"])

    @property
    def n_valid_tokens(self):
        return int((self.lengths - 1).sum())


def chunk_sequences(doc_id, tokens, bos, max_chunks, min_tokens=1):
    """Non-overlapping chunks of ≤ SEQ_LEN−1 document tokens, each prefixed with BOS."""
    out = []
    step = SEQ_LEN - 1
    for c in range(max_chunks):
        seg = tokens[c * step:(c + 1) * step]
        if len(seg) < min_tokens:
            break
        out.append((doc_id, c, [bos] + list(seg)))
    return out


def to_seqset(name, seqs, pad_id):
    N = len(seqs)
    ids = np.full((N, SEQ_LEN), pad_id, dtype=np.int32)
    lengths = np.zeros(N, dtype=np.int32)
    for i, (_, _, s) in enumerate(seqs):
        ids[i, :len(s)] = s
        lengths[i] = len(s)
    return SeqSet(name, ids, lengths, np.array([d for d, _, _ in seqs]), np.array([c for _, c, _ in seqs], np.int32))


def batches(ss: SeqSet, batch_size: int):
    """Length-sorted batches; yields (index array, input_ids [B, n] int64, attention_mask [B, n]) trimmed to max len."""
    import torch

    order = np.argsort(-ss.lengths, kind="stable")
    for b0 in range(0, len(order), batch_size):
        idx = order[b0:b0 + batch_size]
        n = int(ss.lengths[idx].max())
        ids = torch.as_tensor(ss.ids[idx, :n].astype(np.int64))
        am = (torch.arange(n).unsqueeze(0) < torch.as_tensor(ss.lengths[idx]).unsqueeze(1)).long()
        yield idx, ids, am


# ----------------------------------------------------------------------------------------------- multiple choice
def _hs_pre(text):
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    text = text.replace("  ", " ")
    return text


HELLASWAG_TRAIN = HELLASWAG_VAL.with_name("hellaswag-train.arrow")
ARC_EASY_TRAIN = ARC_EASY_TEST.with_name("ai2_arc-train.arrow")
ARC_EASY_VAL = ARC_EASY_TEST.with_name("ai2_arc-validation.arrow")


def hellaswag_items(path=None):
    from datasets import Dataset

    ds = Dataset.from_file(str(path or HELLASWAG_VAL))
    items = []
    for i, d in enumerate(ds):
        ctx = d["ctx_a"] + " " + d["ctx_b"].capitalize()
        items.append({"task": "hellaswag", "id": f"hs-{d['ind']}", "context": _hs_pre(d["activity_label"] + ": " + ctx),
                      "choices": [_hs_pre(e) for e in d["endings"]], "gold": int(d["label"])})
    return items


def piqa_items(split="dev"):
    recs = [json.loads(x) for x in (PIQA_DIR / f"{split}.jsonl").read_text().splitlines() if x.strip()]
    labels = [int(x) for x in (PIQA_DIR / f"{split}-labels.lst").read_text().split()]
    assert len(recs) == len(labels)
    pre = "piqa" if split == "dev" else f"piqa{split}"
    return [{"task": "piqa", "id": f"{pre}-{i}", "context": f"Question: {r['goal']}\nAnswer:",
             "choices": [r["sol1"], r["sol2"]], "gold": lab} for i, (r, lab) in enumerate(zip(recs, labels))]


def arc_easy_items(path=None):
    from datasets import Dataset

    ds = Dataset.from_file(str(path or ARC_EASY_TEST))
    items = []
    for d in ds:
        labs = list(d["choices"]["label"])
        items.append({"task": "arc_easy", "id": d["id"], "context": f"Question: {d['question']}\nAnswer:",
                      "choices": list(d["choices"]["text"]), "gold": labs.index(d["answerKey"])})
    return items


def encode_mc(tok, item, bos):
    """lm-eval-harness style split: continuation tokens = tok(ctx + ' ' + choice)[len(tok(ctx)):].
    Returns per-choice (full token list incl. BOS, continuation start index, continuation length)."""
    ctx = item["context"]
    ctx_enc = tok.encode(ctx)
    out = []
    for ch in item["choices"]:
        whole = tok.encode(ctx + " " + ch)
        cont = whole[len(ctx_enc):]          # harness rule (no re-tokenisation of the context)
        assert len(cont) > 0
        seq = [bos] + ctx_enc + cont
        out.append({"ids": seq, "cont_start": 1 + len(ctx_enc), "cont_len": len(cont), "char_len": len(ch),
                    "prefix_ok": whole[:len(ctx_enc)] == ctx_enc})
    return out
