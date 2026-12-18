"""Global (uncentered) spectrum of Ouro-2.6B loop objects from the saved moments (CPU), same statistics as Stage 1.
  scripts/slurm/submit.sh --cpu --name s6-spec --time 00:10:00 -- scripts/stage6_spectrum.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank import linalg as LA  # noqa: E402
from looprank.common import CACHE, RES, write_json  # noqa: E402

OBJS = ["h1", "d1", "d2", "d3", "c3"]


def main():
    torch.set_num_threads(16)
    st = torch.load(CACHE / "moments" / "ouro26_wt_calib.pt", weights_only=False)
    out = {}
    for k in OBJS:
        if k not in st:
            out[k] = "missing"
            continue
        m = LA.Moments.from_state(st[k])
        w, V = LA.eig_desc(m.second_moment())
        s = LA.spectrum_stats(w.numpy())
        s["n"] = m.n
        s["energy_r"] = {r: float(w[:r].sum() / w.sum()) for r in (32, 128, 512, 1024)}
        out[k] = s
        print(k, {kk: s[kk] for kk in ("entropy_eff_rank", "stable_rank", "rank_50", "rank_90", "rank_99")}, s["energy_r"])
    write_json(RES / "stage6" / "ouro26" / "spectrum_uncentered.json", {"set": "ouro26_wt_calib", "stats": out})


if __name__ == "__main__":
    main()
