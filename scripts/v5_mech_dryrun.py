"""CPU dry run of the Stage 32 data-side code (no model): probe sampling on probe5 and the donor 2 x 2 design with
dev5 receivers (code test only; the real design uses confirm5 receivers after freeze 2). Prints sizes and timings."""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import v5_mechanism as M  # noqa: E402
from looprank.pretrain.data import EvalSet  # noqa: E402

t0 = time.time()
es = EvalSet("probe5")
sel, meta, lab, pos_u, info = M.probe_data(es)
print("probe5 windows", len(es), "union positions", len(meta["U"]), f"{time.time() - t0:.0f}s")
for t in sel:
    n = {s: len(v) for s, v in sel[t].items()}
    ncls = len(np.unique(lab[t][sel[t][0]]))
    print(t, n, "classes(train)", ncls)
t0 = time.time()
design, dm = M.donor_design(EvalSet("dev5"), EvalSet("stat5"), n_rec=300)
print("donor design", len(design), dm, f"{time.time() - t0:.0f}s")
sims = np.array([[r["same_sim"][2], r["same_dif"][2], r["diff_sim"][2], r["diff_dif"][2]] for r in design])
print("mean cosine D1..D4", sims.mean(0).round(3))
print("example", design[0])
