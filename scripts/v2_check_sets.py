"""Sanity check of the confirmation LM sweeps (CPU): document/token counts and absolute NLLs per set."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank.common import RES2  # noqa: E402

for d in sorted((RES2 / "confirm").glob("*lm_*")):
    df = pd.read_parquet(d / "per_doc.parquet")
    g = df.groupby("cfg")[["nll", "n_tok"]].sum()
    f4 = g.loc["BASE|full4", "nll"] / g.loc["BASE|full4", "n_tok"]
    st = g.loc["BASE|static", "nll"] / g.loc["BASE|static", "n_tok"]
    print(f"{d.name:24s} docs {df.doc.nunique():4d} tokens {int(g.loc['BASE|full4', 'n_tok']):7d} "
          f"full4 {f4:.6f} static {st:.6f} D {st - f4:.6f} first docs {sorted(df.doc.unique())[:3]}")
