"""Stage 32, P6 (PILOT_V5_PLAN.md §10.2): build and FREEZE the context-dependent word-sense task (CPU job).

No labelled WiC-style data is available on the compute nodes, so the sense of an ambiguous single-token word is
labelled by an auditable rule on natural text (sense5 pool, disjoint from every train / eval set):
  * candidate words and, for each of their two senses, a hand-written keyword list (below, fixed before any probe);
  * an occurrence of the lowercase word token at in-document offset p >= 64 is labelled with sense s if the 64 tokens
    BEFORE it contain >= 1 keyword of sense s and none of the other sense (prefix only; no future information);
  * keywords are single tokens ("▁kw" and "▁Kw" forms that are single tokens; multi-token keywords are dropped);
  * keyword-disjoint split: the surviving keywords of each sense, in listed order, alternate into halves K1 / K2;
    a sample belongs to half h if all of its sense keywords in the prefix are in K_h (mixed samples are dropped);
    probes train on one half and test on the other (both directions), so detecting a specific keyword cannot transfer;
  * position balance: target position in the model window = min(p, 511); 8 position buckets on [64, 511]; within each
    (word, half, bucket) both senses are subsampled to the same count (seeded);
  * selection rule (pre-registered): a word is kept if each (sense, half) cell has >= MIN_CELL samples after balancing;
    cells are capped at CAP samples (seeded subsample);
  * lexical-item-disjoint task: words whose two senses carry opposite attributes (0 = living organism / natural object,
    1 = human-made artifact, institution or abstract/technical concept) are split into two word groups (alternating in
    listed order); a probe trained on the attribute of group-1 words is tested on group-2 words and vice versa.
Outputs: configs/pilot_v5/sense_lexicon.json (frozen; pushed before any probe result), cache/pilot_v5/mech/sense_samples.npz
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
TOK = ROOT / "data" / "raw" / "tok_llama2_32k" / "tokenizer.json"
SENSE = ROOT / "cache" / "pilot_v5" / "data" / "sense5.npz"
OUT_J = ROOT / "configs" / "pilot_v5" / "sense_lexicon.json"
OUT_N = ROOT / "cache" / "pilot_v5" / "mech" / "sense_samples.npz"
PREFIX = 64
SEQ = 512
MIN_CELL = 40
CAP = 250
SEED = 2026122132
NB = 8

# word: [(sense name, attribute or None, [keywords...]), (sense name, attribute or None, [keywords...])]
LEXICON = {
    "bank": [("river", 0, ["river", "shore", "stream", "creek", "erosion", "flood", "canal", "lake", "water", "fishing"]),
             ("finance", 1, ["money", "loan", "deposit", "credit", "financial", "cash", "savings", "mortgage", "account",
                             "banking", "loans", "interest"])],
    "bat": [("animal", 0, ["wings", "cave", "nocturnal", "mammal", "echolocation", "insects", "colony", "vampire",
                           "species", "caves"]),
            ("sport", 1, ["baseball", "cricket", "ball", "swing", "pitcher", "batting", "inning", "wicket", "bowler",
                          "innings"])],
    "crane": [("bird", 0, ["bird", "birds", "wetland", "feathers", "migration", "nest", "heron", "species", "wetlands"]),
              ("machine", 1, ["construction", "lift", "load", "tower", "operator", "cargo", "steel", "truck", "lifting"])],
    "mouse": [("animal", 0, ["cat", "rodent", "mice", "cheese", "rat", "rats", "trap", "tail", "cats", "rodents"]),
              ("device", 1, ["click", "computer", "keyboard", "cursor", "screen", "button", "wireless", "scroll", "laptop",
                             "USB"])],
    "seal": [("animal", 0, ["ocean", "marine", "whale", "fur", "pup", "ice", "walrus", "sea", "whales", "pups"]),
             ("closure", 1, ["wax", "envelope", "document", "airtight", "official", "stamp", "tight", "leak", "signature",
                             "rubber"])],
    "bass": [("fish", 0, ["fish", "fishing", "lake", "catch", "lure", "trout", "angler", "bait", "anglers"]),
             ("music", 1, ["guitar", "music", "drum", "band", "sound", "notes", "singer", "amp", "drums", "guitarist"])],
    "plant": [("organism", 0, ["leaves", "seeds", "soil", "flower", "roots", "garden", "sunlight", "species", "flowers",
                               "grow"]),
              ("factory", 1, ["power", "factory", "nuclear", "manufacturing", "workers", "production", "energy",
                              "facility", "coal", "electricity"])],
    "cell": [("biology", 0, ["membrane", "DNA", "protein", "nucleus", "organism", "tissue", "molecules", "bacteria",
                             "proteins", "mitochondria"]),
             ("device_prison", 1, ["phone", "prison", "battery", "mobile", "inmates", "jail", "solar", "phones",
                                   "prisoner", "batteries"])],
    "spring": [("season", None, ["summer", "winter", "season", "autumn", "seasons", "bloom", "April", "March"]),
               ("coil", None, ["coil", "metal", "tension", "compressed", "steel", "mechanism", "pressure", "valve"])],
    "trunk": [("tree_animal", 0, ["tree", "branches", "elephant", "bark", "roots", "leaves", "trees", "elephants"]),
              ("car", 1, ["car", "luggage", "vehicle", "hood", "storage", "bags", "suitcase", "seat"])],
    "mole": [("animal", 0, ["animal", "burrow", "garden", "underground", "tunnel", "rodent", "lawn", "tunnels"]),
             ("chemistry", 1, ["molecules", "atoms", "grams", "chemical", "mass", "molar", "chemistry", "molecule"])],
    "palm": [("tree", None, ["tree", "trees", "coconut", "tropical", "beach", "oil", "leaves", "dates"]),
             ("hand", None, ["hand", "fingers", "wrist", "thumb", "hands", "finger", "grip", "arm"])],
    "organ": [("body", 0, ["heart", "liver", "kidney", "transplant", "body", "tissue", "donor", "lungs", "kidneys",
                           "donors"]),
              ("instrument", 1, ["church", "music", "pipes", "keyboard", "played", "piano", "musician", "choir"])],
    "match": [("fire", None, ["fire", "light", "burn", "flame", "lit", "candle", "stick", "smoke"]),
              ("game", None, ["game", "team", "win", "player", "score", "tournament", "goal", "league"])],
    "bark": [("dog", None, ["dog", "dogs", "barking", "puppy", "loud", "growl", "pet"]),
             ("tree", None, ["tree", "trees", "wood", "trunk", "branches", "oak", "pine"])],
    "fan": [("person", 0, ["fans", "supporters", "concert", "fanbase", "celebrity", "audience", "singer"]),
            ("device", 1, ["air", "cooling", "blade", "blades", "ceiling", "electric", "motor", "heat"])],
    "pupil": [("eye", None, ["eye", "eyes", "iris", "retina", "lens", "dilated", "vision"]),
              ("student", None, ["school", "teacher", "teachers", "students", "class", "classroom", "education"])],
    "tank": [("military", None, ["army", "military", "soldiers", "war", "gun", "armored", "troops"]),
             ("container", None, ["water", "fish", "fuel", "gas", "aquarium", "gallon", "gallons"])],
    "rock": [("stone", 0, ["stone", "stones", "granite", "mineral", "minerals", "geology", "sediment", "volcanic"]),
             ("music", 1, ["band", "music", "guitar", "album", "songs", "punk", "concert", "singer"])],
    "virus": [("biological", 0, ["infection", "disease", "cells", "immune", "flu", "vaccine", "bacteria", "patients"]),
              ("software", 1, ["computer", "software", "malware", "antivirus", "email", "hackers", "files", "infected"])],
    "web": [("spider", 0, ["spider", "spiders", "silk", "insects", "insect", "prey"]),
            ("internet", 1, ["internet", "site", "online", "browser", "page", "pages", "website", "server"])],
    "python": [("snake", 0, ["snake", "snakes", "reptile", "species", "prey", "reptiles", "zoo"]),
               ("programming", 1, ["code", "programming", "script", "Java", "library", "function", "software", "install"])],
    "root": [("plant", 0, ["plant", "plants", "soil", "tree", "leaves", "stem", "growth", "seeds"]),
             ("math_computing", 1, ["square", "equation", "number", "user", "directory", "admin", "password", "numbers"])],
    "bug": [("insect", 0, ["insect", "insects", "beetle", "species", "garden", "spider", "bite"]),
            ("software", 1, ["software", "code", "fix", "fixed", "error", "program", "developers", "version"])],
    "horn": [("animal", 0, ["animal", "rhino", "cattle", "bull", "antelope", "goat", "deer"]),
             ("instrument_car", 1, ["car", "honk", "trumpet", "music", "band", "orchestra", "player"])],
    "tongue": [("body", 0, ["mouth", "teeth", "taste", "lips", "throat", "tooth"]),
               ("language", 1, ["language", "native", "speak", "mother", "languages", "spoken"])],
}


def single_ids(tok, word, both_cases=True):
    out = []
    forms = [word] + ([word[0].upper() + word[1:]] if both_cases and word[0].islower() else [])
    for f in forms:
        i = tok.token_to_id("▁" + f)
        if i is not None:
            out.append(int(i))
    return out


def main():
    tok = Tokenizer.from_file(str(TOK))
    z = np.load(SENSE)
    toks, offs = z["tokens"], z["offsets"]
    doc_of = np.repeat(np.arange(len(offs) - 1), np.diff(offs))
    rng = np.random.default_rng(SEED)
    lex, words = {}, []
    for w, senses in LEXICON.items():
        t = tok.token_to_id("▁" + w)
        e = {"target_token": "▁" + w, "target_id": None if t is None else int(t), "senses": []}
        for (sn, attr, kws) in senses:
            kept, dropped = [], []
            for k in kws:
                ids = single_ids(tok, k)
                (kept if ids else dropped).append(k)
            halves = {k: (1 if j % 2 == 0 else 2) for j, k in enumerate(kept)}
            e["senses"].append({"name": sn, "attribute": attr, "keywords_kept": kept, "keywords_dropped_multitoken": dropped,
                                "keyword_half": halves, "keyword_ids": {k: single_ids(tok, k) for k in kept}})
        e["eligible_target"] = t is not None
        lex[w] = e
        if t is not None:
            words.append(w)
    # ---- mine occurrences
    rows = []
    bucket_edges = np.linspace(PREFIX, SEQ, NB + 1)
    for wi, w in enumerate(words):
        e = lex[w]
        lut = {}
        for si, s in enumerate(e["senses"]):
            for k, ids in s["keyword_ids"].items():
                for i in ids:
                    lut.setdefault(i, set()).add((si, s["keyword_half"][k]))
        occ = np.flatnonzero(toks == e["target_id"])
        p_in = occ - offs[doc_of[occ]]
        occ = occ[p_in >= PREFIX]
        n_both = n_none = n_mixed = 0
        for i in occ:
            hits = set()
            for t in toks[i - PREFIX:i].tolist():
                if t in lut:
                    hits |= lut[t]
            ss = {s for s, _ in hits}
            if len(ss) == 0:
                n_none += 1
                continue
            if len(ss) == 2:
                n_both += 1
                continue
            s = ss.pop()
            hs = {h for _, h in hits}
            if len(hs) == 2:
                n_mixed += 1
                continue
            d = int(doc_of[i])
            p = int(i - offs[d])
            pos = min(p, SEQ - 1)
            b = int(min(np.searchsorted(bucket_edges, pos, side="right") - 1, NB - 1))
            rows.append((wi, s, hs.pop(), d, p, int(i), pos, b))
        e["mining"] = {"occurrences_p_ge_64": int(len(occ)), "no_keyword": n_none, "both_senses": n_both,
                       "mixed_halves": n_mixed}
    R = np.array(rows, dtype=np.int64).reshape(-1, 8)
    # ---- position balance within (word, half, bucket), then cap per (word, sense, half)
    keep = []
    for wi, w in enumerate(words):
        e = lex[w]
        cells = {}
        for h in (1, 2):
            idx_h = []
            for b in range(NB):
                g = [np.flatnonzero((R[:, 0] == wi) & (R[:, 2] == h) & (R[:, 7] == b) & (R[:, 1] == s)) for s in (0, 1)]
                m = min(len(g[0]), len(g[1]))
                for s in (0, 1):
                    idx_h.append(rng.choice(g[s], m, replace=False) if m else np.zeros(0, np.int64))
            idx_h = np.concatenate(idx_h)
            for s in (0, 1):
                sel = idx_h[R[idx_h, 1] == s]
                cells[(s, h)] = sel
        n_min = min(len(v) for v in cells.values())
        e["cell_counts_balanced"] = {f"sense{s}_half{h}": int(len(v)) for (s, h), v in cells.items()}
        e["selected"] = bool(n_min >= MIN_CELL)
        if not e["selected"]:
            continue
        for (s, h), v in cells.items():
            # keep both senses equal within each half after the cap (cap applied to the per-half minimum)
            m = min(CAP, len(cells[(0, h)]), len(cells[(1, h)]))
            keep.append(rng.choice(v, m, replace=False) if len(v) > m else v)
    keep = np.sort(np.concatenate(keep)) if keep else np.zeros(0, np.int64)
    S = R[keep]
    sel_words = [w for w in words if lex[w]["selected"]]
    attr_words = [w for w in sel_words if {s["attribute"] for s in lex[w]["senses"]} == {0, 1}]
    groups = {w: (1 if j % 2 == 0 else 2) for j, w in enumerate(attr_words)}
    attr = np.array([lex[words[r[0]]]["senses"][r[1]]["attribute"] if words[r[0]] in groups else -1 for r in S], np.int64)
    wgroup = np.array([groups.get(words[r[0]], 0) for r in S], np.int64)
    OUT_N.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_N, word=S[:, 0], sense=S[:, 1], half=S[:, 2], doc=S[:, 3], p=S[:, 4], abs_idx=S[:, 5],
                        pos=S[:, 6], bucket=S[:, 7], attribute=attr, word_group=wgroup)
    sha = hashlib.sha256(OUT_N.read_bytes()).hexdigest()
    out = {"frozen": "2026-12-21, before any Stage 32 probe or intervention result (PILOT_V5_PLAN.md §10.2)",
           "rules": {"prefix_tokens": PREFIX, "seq": SEQ, "min_cell": MIN_CELL, "cap_per_cell": CAP, "seed": SEED,
                     "position_buckets": bucket_edges.tolist(), "label_rule": "keywords of exactly one sense in the "
                     "64-token prefix; all of them in one keyword half", "split_keyword_disjoint": "train half 1 -> "
                     "test half 2 and train half 2 -> test half 1, per word, binary sense",
                     "split_lexical_item_disjoint": "attribute probe trained on word group 1, tested on group 2 and "
                     "vice versa", "base_capability_check": "h4 (full, final) probe on the keyword-disjoint test must "
                     "exceed chance by >= 10 points (macro over words); otherwise P6 is INCONCLUSIVE"},
           "source": {"sense5": str(SENSE.relative_to(ROOT)), "sense5_sha256": hashlib.sha256(SENSE.read_bytes()).hexdigest(),
                      "tokenizer_sha256": hashlib.sha256(TOK.read_bytes()).hexdigest()},
           "words_index": words, "selected_words": sel_words, "lexical_item_words": attr_words, "word_groups": groups,
           "n_samples": int(len(S)), "samples_file": str(OUT_N.relative_to(ROOT)), "samples_sha256": sha,
           "lexicon": lex}
    OUT_J.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"{len(words)} candidate words with a single-token target; selected {len(sel_words)}: {sel_words}")
    print(f"lexical-item-disjoint words: {attr_words}")
    for w in words:
        e = lex[w]
        print(f"{w:8s} sel={e['selected']!s:5s} {e['mining']} {e['cell_counts_balanced']}")
    print("samples", len(S), sha)


if __name__ == "__main__":
    sys.exit(main())
