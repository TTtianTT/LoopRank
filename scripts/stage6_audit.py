"""Stage 6 audit (GPU, P1): Ouro-2.6B. Tokenizer identity with Ouro-1.4B (so the processed token ids are reused),
explicit loop vs official forward, static-only == 2-loop readout, frozen parameters.
  scripts/slurm/submit.sh --name s6-audit --time 00:15:00 -- scripts/stage6_audit.py --model ByteDance/Ouro-2.6B
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage0_audit import cmp, nll_of  # noqa: E402
from looprank.common import DATA, RES, env_record, job_info, write_json  # noqa: E402
from looprank.data import SeqSet, batches  # noqa: E402
from looprank.loops import OuroLoop, Policy, natural_trajectory, run_policy  # noqa: E402
from looprank.metrics import shift_labels  # noqa: E402
from looprank.model_io import MODEL_REVISIONS, load_model, load_tokenizer, param_fingerprint  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-2.6B")
    a = ap.parse_args()
    t0 = time.time()
    rep = {"env": env_record(), "model_id": a.model, "revision": MODEL_REVISIONS[a.model]}
    t_ref = load_tokenizer("ByteDance/Ouro-1.4B")
    t_new = load_tokenizer(a.model)
    rep["tokenizer_vocab_identical_to_1.4B"] = t_ref.get_vocab() == t_new.get_vocab()
    rep["tokenizer_special_identical"] = t_ref.all_special_ids == t_new.all_special_ids and t_ref.bos_token_id == t_new.bos_token_id
    probe = "The quick brown fox = Valkyria Chronicles III = \n 1 @,@ 000 km"
    rep["tokenizer_encode_identical"] = t_ref(probe)["input_ids"] == t_new(probe)["input_ids"]
    model = load_model(a.model)
    lm = OuroLoop(model)
    cfg = model.config
    rep["model"] = {"T": lm.T, "L": lm.L, "d": lm.d, "vocab": cfg.vocab_size, "n_params": sum(p.numel() for p in model.parameters()),
                    "dtype": str(lm.dtype)}
    fp0 = param_fingerprint(model)
    dev = SeqSet.load(DATA / "wt_dev.npz")
    _, ids, am = next(batches(dev, 8))
    ids_d, am_d = ids.to(lm.device), am.to(lm.device)
    labels, valid = shift_labels(ids_d, am_d)
    vb = valid.bool()
    with torch.no_grad():
        off = model(input_ids=ids_d, attention_mask=am_d, use_cache=False, exit_at_step=lm.T - 1, use_weighted_exit=False).logits
        ctx = lm.prepare(ids, am)
        ctx["valid"] = ctx["attention_mask"].bool()
        traj = natural_trajectory(lm, ctx)
        mine = lm.readout(traj[lm.T])
        h_static, _ = run_policy(lm, ctx, traj, Policy("static", static_only=True))
        rep["A_official_vs_explicit_logits"] = cmp(mine, off, vb)
        rep["F_static_only_vs_readout2_hidden_maxabs"] = float((h_static.float() - traj[2].float()).abs().max())
        rep["nll"] = {"full": nll_of(mine, labels, valid), "official": nll_of(off, labels, valid),
                      **{f"readout{t}": nll_of(lm.readout(traj[t]), labels, valid) for t in range(1, lm.T + 1)}}
        rep["state_norms"] = {f"h{t}": float(traj[t][am_d.bool()].float().norm(dim=-1).mean())
                              for t in range(lm.T + 1)}
    rep["K_frozen_params"] = fp0 == param_fingerprint(model)
    rep["elapsed_s"] = time.time() - t0
    out = RES / "stage6" / {"ByteDance/Ouro-2.6B": "ouro26"}.get(a.model, a.model.split("/")[-1])
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "audit.json", rep)
    job_info({"script": "stage6_audit", "model": a.model})
    print(rep)


if __name__ == "__main__":
    main()
