"""Check that checkpoints written before the stack_fn alias fix hold identical tensors under stack.* and
stack_fn._orig_mod.* and load strictly into a fresh model (CPU)."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looprank.pretrain.model import ArchConfig, LMConfig, LoopLM  # noqa: E402

for ck in sys.argv[1:]:
    sd = torch.load(ck, map_location="cpu", weights_only=False)
    msd = sd["model"]
    dup = [k for k in msd if k.startswith("stack_fn.")]
    same = all(torch.equal(msd[k], msd["stack." + k.split("._orig_mod.", 1)[1]]) for k in dup if "._orig_mod." in k)
    m = LoopLM(LMConfig(**sd["cfg"]["lm"]), ArchConfig(**sd["cfg"]["arch"]), seed=sd["cfg"]["seed"])
    m.load_state_dict(msd)
    print(ck, f"dup_keys={len(dup)} identical={same} strict_load=ok")
