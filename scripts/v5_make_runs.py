"""Pilot v5 run configurations (PILOT_V5_PLAN.md §3–§9). Writes configs/pilot_v5/runs/<stage>/<name>-s<seed>.json.

    scripts/v5_make_runs.py screen [--he-cal results/pilot_v5/audit/he_calibration.json]   # 100M, seed 0 (Stage 27-30)
    scripts/v5_make_runs.py train1b --names R3,O50,O0 --seeds 0,1,2 [--lr 1e-3]               # 1B (train3, tag 3)
    scripts/v5_make_runs.py train3b --names R3,A3-FM-S --seeds 3,4,5                          # 3B (train4, tag 4)

Pure file generation (no computation). Every configuration differs from the reused v3 / v4 runs of the same scale only
in the architecture (and, for Stage 30, the learning rate): same data stream, window order, seeds, schedule, optimizer,
batch, clip, evaluation points.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs" / "pilot_v5" / "runs"


def R(inj, label, **kw):
    return {"kind": "R", "loops": 4, "inj": inj, "label": label, **kw}


def H(gate_kind, mix, label, **kw):
    return {"kind": "H", "loops": 4, "gate_kind": gate_kind, "mix": mix, "label": label, **kw}


def O(rho, label, reset="carry", **kw):
    return {"kind": "O", "loops": 4, "rho": rho, "reset": reset, "label": label, **kw}


ARCH = {
    "A4": {"kind": "A", "loops": 4}, "A3": {"kind": "A", "loops": 3}, "A2": {"kind": "A", "loops": 2},
    "S256": {"kind": "S", "loops": 4, "r": 256}, "S256-v5": {"kind": "S", "loops": 4, "r": 256},
    "A3-FM-S": {"kind": "A", "loops": 3},
    # ---- Stage 27: input injection
    "R1-0.1": R("scalar_fixed", "R1-0.1", alpha=0.1), "R1-0.25": R("scalar_fixed", "R1-0.25", alpha=0.25),
    "R1-0.5": R("scalar_fixed", "R1-0.5", alpha=0.5), "R1-1.0": R("scalar_fixed", "R1-1.0", alpha=1.0),
    "R2": R("scalar", "R2"), "R3": R("channel", "R3"), "R4": R("channel_res", "R4"), "R5": R("dense", "R5"),
    "R6r": R("scalar", "R6r", inj_src="e_raw"), "R6n": R("scalar", "R6n", inj_src="e_norm"),
    "R6c": R("channel", "R6c", inj_src="e_norm"),
    "R7s2": R("hist_scalar", "R7s2", hist_w=2), "R7c2": R("hist_channel", "R7c2", hist_w=2),
    "R7c1": R("hist_channel", "R7c1", hist_w=1),
    # ---- Stage 28: hard vs soft
    **{f"HA-{g}": H("fixed", "anchor", f"HA-{g}", g=g) for g in (0.25, 0.5, 0.75, 0.9)},
    **{f"HR-{g}": H("fixed", "residual", f"HR-{g}", g=g) for g in (0.25, 0.5, 0.75, 0.9)},
    "HA-ls": H("learned_scalar", "anchor", "HA-ls", g=0.5), "HR-ls": H("learned_scalar", "residual", "HR-ls", g=0.5),
    "HA-ls95": H("learned_scalar", "anchor", "HA-ls95", g=0.95),
    "HA-lc": H("learned_channel", "anchor", "HA-lc", g=0.5), "HR-lc": H("learned_channel", "residual", "HR-lc", g=0.5),
    "HA-rp": H("random_pair", "anchor", "HA-rp", mask_seed=0), "HR-rp": H("random_pair", "residual", "HR-rp", mask_seed=0),
    **{f"HA-bm{e}": H("bimodal", "anchor", f"HA-bm{e}", g=e) for e in (0.05, 0.1, 0.25)},
    **{f"HR-bm{e}": H("bimodal", "residual", f"HR-bm{e}", g=e) for e in (0.05, 0.1, 0.25)},
    "HE-tok": H("energy_token", "residual", "HE-tok"), "HE-tokd": H("energy_token_detach", "residual", "HE-tokd"),
    "HE-sqrt": H("energy_fixed", "residual", "HE-sqrt", alphas=(0.5 ** 0.5, 0.5 ** 0.5)),
    # Rectified Looped Transformer (arXiv 2611.16265) style scalar damping, formula-level adaptation (PLAN §R1):
    # x' = (1 − η) x + η y with η_k = 1/(K − k) at the two intermediate boundaries (K = 4, k = 1, 2 → 1/3, 1/2)
    "HR-rect": H("energy_fixed", "residual", "HR-rect", alphas=(1.0 / 3.0, 0.5)),
    # HE-cal: alphas filled from the calibration file
    # ---- Stage 29: overlap
    "O75": O(0.75, "O75"), "O50": O(0.5, "O50"), "O25": O(0.25, "O25"), "O0": O(0.0, "O0"),
    "O50a": O(0.5, "O50a", "anchor"), "O0a": O(0.0, "O0a", "anchor"),
    "RM-step": O(1.0, "RM-step", mask_mode="step_random", mask_seed=0),
    "RM-indep": O(1.0, "RM-indep", mask_mode="step_random_indep", mask_seed=0),
    "RM-cyc4": O(1.0, "RM-cyc4", mask_mode="cycle4", mask_seed=0),
}

COMMON = {"lm": {}, "batch_seqs": 128, "warmup": 100, "decay_frac": 0.2, "wd": 0.1, "betas": [0.9, 0.95], "clip": 1.0,
          "save_tokens_m": [], "compile": True, "eval_bs": 64, "pilot": "v5", "stable_end_opt": False}
SCALE = {
    "screen": {"steps": 1536, "eval_tokens_m": [5, 10, 25, 50, 75], "eval_sets": ["dev5", "dev3"], "log_every": 25,
               "train_data": "train3", "stream_tag": 3, "save_model_tokens_m": [], "save_stable_end": False,
               "eval_in_decay": False},
    "train1b": {"steps": 15360, "eval_tokens_m": [50, 100, 200, 300, 500, 750], "eval_sets": ["dev5", "dev3"],
                "log_every": 50, "train_data": "train3", "stream_tag": 3, "save_model_tokens_m": [],
                "save_stable_end": True, "eval_in_decay": False},
    "train3b": {"steps": 45776, "eval_tokens_m": [100, 250, 500, 750, 1000, 1500, 2000, 2500],
                "eval_sets": ["dev5", "dev4", "dev3"], "log_every": 50, "train_data": "train4", "stream_tag": 4,
                "save_model_tokens_m": [1000], "save_stable_end": True, "eval_in_decay": True},
}
A3FM_STEPS = {"train1b": 19417, "train3b": 57867}     # A3 with the training FLOPs of A4 = S256 (same as v3/v4 A3-FM)


def lr_tag(lr):
    return "" if abs(lr - 1e-3) < 1e-12 else f"-lr{lr:g}"


def make(stage, name, seed, lr=1e-3, arch=None, save_model_tokens_m=None):
    cfg = {**COMMON, **SCALE[stage], "seed": seed, "lr": lr, "arch": dict(arch or ARCH[name]),
           "name": f"{name}{lr_tag(lr)}-s{seed}", "stage": stage}
    if name == "A3-FM-S":
        cfg["steps"] = A3FM_STEPS[stage]
        if stage == "train3b":
            cfg["eval_tokens_m"] = cfg["eval_tokens_m"] + [3000, 3500]
    if save_model_tokens_m is not None:
        cfg["save_model_tokens_m"] = list(save_model_tokens_m)
    p = OUT / stage / f"{cfg['name']}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, indent=1))
    return p


SCREEN_27 = ["R1-0.1", "R1-0.25", "R1-0.5", "R1-1.0", "R2", "R3", "R5", "R6r", "R6n", "R6c", "R7s2", "R7c2", "R7c1",
             "S256-v5"]
SCREEN_28 = ["HA-0.25", "HA-0.5", "HA-0.75", "HA-0.9", "HR-0.25", "HR-0.5", "HR-0.75", "HR-0.9", "HA-ls", "HR-ls",
             "HA-ls95", "HA-lc", "HR-lc", "HA-rp", "HR-rp", "HA-bm0.05", "HA-bm0.1", "HA-bm0.25", "HR-bm0.05",
             "HR-bm0.1", "HR-bm0.25", "HE-tok", "HE-tokd", "HE-sqrt", "HE-cal", "HR-rect"]
SCREEN_29 = ["O75", "O50", "O25", "O0", "O50a", "O0a", "RM-step", "RM-indep", "RM-cyc4"]
SCREEN_LR = [("A4", 1.5e-3), ("A4", 2.5e-3), ("S256", 1.5e-3), ("S256", 2.5e-3), ("R3", 1.5e-3), ("R3", 2.5e-3),
             ("A3", 1.5e-3), ("A3", 2.5e-3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["screen", "train1b", "train3b"])
    ap.add_argument("--he-cal", default=None, help="calibration json (alphas per boundary) for HE-cal")
    ap.add_argument("--he-cal-key", default="screen")
    ap.add_argument("--only", default="", help="screen: write only these names (comma-separated)")
    ap.add_argument("--names", default="")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--save-model-tokens-m", default=None)
    a = ap.parse_args()
    made = []
    if a.stage == "screen":
        only = set(a.only.split(",")) - {""}
        for n in SCREEN_27 + SCREEN_28 + SCREEN_29:
            if only and n not in only:
                continue
            if n == "HE-cal":
                if not a.he_cal:
                    print("HE-cal skipped (no calibration file yet)")
                    continue
                al = json.loads(Path(a.he_cal).read_text())[a.he_cal_key]["alpha_per_boundary"]
                made.append(make("screen", n, 0, arch=H("energy_fixed", "residual", "HE-cal", alphas=tuple(al))))
            else:
                made.append(make("screen", n, 0))
        for n, lr in SCREEN_LR:
            if not only:
                made.append(make("screen", n, 0, lr=lr))
    else:
        smt = [float(x) for x in a.save_model_tokens_m.split(",")] if a.save_model_tokens_m else None
        for n in a.names.split(","):
            arch = None
            if n == "HE-cal":
                al = json.loads(Path(a.he_cal).read_text())[a.he_cal_key]["alpha_per_boundary"]
                arch = H("energy_fixed", "residual", "HE-cal", alphas=tuple(al))
            for s in (int(x) for x in a.seeds.split(",")):
                made.append(make(a.stage, n, s, lr=a.lr, arch=arch, save_model_tokens_m=smt))
    for p in made:
        print(p.relative_to(ROOT))
    print(len(made), "configs")


if __name__ == "__main__":
    main()
