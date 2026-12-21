"""P6 sample audit (CPU): every sample must belong to keyword half 1 or 2 (each is then tested exactly once)."""
import json, numpy as np
from pathlib import Path
R = Path("/dataset1/zailong/workspace/LoopRank")
lexj = json.loads((R / "configs/pilot_v5/sense_lexicon.json").read_text())
s = np.load(R / lexj["samples_file"])
print({k: s[k].shape for k in s.files})
print("half", np.unique(s["half"], return_counts=True))
print("attribute", np.unique(s["attribute"], return_counts=True))
print("word_group", np.unique(s["word_group"], return_counts=True))
print("sense", np.unique(s["sense"], return_counts=True))
