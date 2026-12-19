"""Per-task downstream table for the confirmation arms (CPU): seed-mean acc_norm and drop vs full 4 loops."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank.common import RES2, ROOT  # noqa: E402

cfg = json.loads((ROOT / "configs" / "pilot_v2_confirm.json").read_text())
mc = pd.read_csv(RES2 / "confirm" / "analysis" / "mc.csv")
mc = mc[mc.metric == "acc_norm"]
arm_of = {f"IF|{k}": v["arm"] for k, v in cfg["ifaces"].items()}
mc["arm"] = mc.policy.map(lambda p: arm_of.get(p, p))
tab = mc.groupby(["arm", "task"]).agg(acc=("acc", "mean"), drop_pp=("drop_pp", "mean"), drop_vs3_pp=("drop_vs3_pp", "mean"),
                                       n_seeds=("policy", "count")).reset_index()
full = mc[mc.policy == "BASE|full2"][["task"]].assign()
wide = tab.pivot(index="arm", columns="task", values="acc").round(2)
wide["macro_drop_pp"] = tab.groupby("arm").drop_pp.mean().round(2)
wide["macro_drop_vs3_pp"] = tab.groupby("arm").drop_vs3_pp.mean().round(2)
out = RES2 / "confirm" / "analysis" / "mc_arms_acc_norm.csv"
wide.to_csv(out)
pd.set_option("display.width", 200)
print(wide.sort_values("macro_drop_pp").to_string())
