"""Manifest of large local (uncommitted) artifacts: path, size, sha256 and the command that generates them (CPU).
  scripts/slurm/submit.sh --cpu --name manifest --time 00:10:00 -- scripts/artifact_manifest.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looprank.common import MANIFESTS, ROOT, sha256_file, write_json  # noqa: E402

GEN = {
    "data/processed/wt_": "scripts/prep_data.py", "data/processed/c4_": "scripts/prep_data.py",
    "data/processed/mc_": "scripts/prep_data.py", "data/processed/qwen_": "scripts/prep_qwen.py",
    "data/processed/wt_calib_big": "scripts/prep_calib_big.py",
    "cache/pilot_v1/moments/grads_": "scripts/stage3_grads.py", "cache/pilot_v1/moments/gradnorm_": "scripts/stage3_grads.py",
    "cache/pilot_v1/moments/ouro26_grads": "scripts/stage3_grads.py --model ByteDance/Ouro-2.6B --prefix ouro26_",
    "cache/pilot_v1/moments/ouro26_gradnorm": "scripts/stage3_grads.py --model ByteDance/Ouro-2.6B --prefix ouro26_",
    "cache/pilot_v1/moments/ouro26_wt": "scripts/stage1_moments.py --model ByteDance/Ouro-2.6B --prefix ouro26_ --sets wt_calib",
    "cache/pilot_v1/moments/qwen_": "scripts/stage6_dense.py",
    "cache/pilot_v1/moments/": "scripts/stage1_moments.py", "cache/pilot_v1/stage1/": "scripts/stage1_moments.py",
    "cache/pilot_v1/bases/ouro26_": "scripts/stage3_learn.py --model ByteDance/Ouro-2.6B --prefix ouro26_ --runs 128:cpca",
    "cache/pilot_v1/bases/learned_r64_cpca_big": "scripts/stage3_learn.py --runs 64:cpca,128:cpca --lrs 1e-3,3e-3,1e-2 --steps 1000 --patience 6 --suffix _big --train-set wt_calib_big",
    "cache/pilot_v1/bases/learned_r128_cpca_big": "scripts/stage3_learn.py --runs 64:cpca,128:cpca --lrs 1e-3,3e-3,1e-2 --steps 1000 --patience 6 --suffix _big --train-set wt_calib_big",
    "cache/pilot_v1/bases/learned_r32_cpca_x": "scripts/stage3_learn.py --runs 32:cpca,64:cpca,128:cpca --lrs 1e-3,3e-3,1e-2 --steps 1000 --patience 6 --suffix _x",
    "cache/pilot_v1/bases/learned_r64_cpca_x": "scripts/stage3_learn.py --runs 32:cpca,64:cpca,128:cpca --lrs 1e-3,3e-3,1e-2 --steps 1000 --patience 6 --suffix _x",
    "cache/pilot_v1/bases/learned_r128_cpca_x": "scripts/stage3_learn.py --runs 32:cpca,64:cpca,128:cpca --lrs 1e-3,3e-3,1e-2 --steps 1000 --patience 6 --suffix _x",
    "cache/pilot_v1/bases/learned_r256_cpca_x": "scripts/stage3_learn.py --runs 256:cpca,512:cpca --lrs 1e-3,3e-3,1e-2 --steps 1000 --patience 6 --suffix _x",
    "cache/pilot_v1/bases/learned_r512_cpca_x": "scripts/stage3_learn.py --runs 256:cpca,512:cpca --lrs 1e-3,3e-3,1e-2 --steps 1000 --patience 6 --suffix _x",
    "cache/pilot_v1/bases/learned_": "scripts/stage3_learn.py (P0: --runs 64:cpca,128:cpca,64:rand,128:rand)",
}


def gen_for(rel):
    best = ""
    for k in GEN:
        if rel.startswith(k) and len(k) > len(best):
            best = k
    return GEN.get(best, "")


def main():
    rows = []
    tot = 0
    for top in ("data/processed", "cache/pilot_v1"):
        for p in sorted((ROOT / top).rglob("*")):
            if p.is_file():
                rel = str(p.relative_to(ROOT))
                n = p.stat().st_size
                tot += n
                rows.append({"path": rel, "bytes": n, "sha256": sha256_file(p), "generated_by": gen_for(rel)})
    write_json(MANIFESTS / "local_artifacts.json", {"note": "not committed (size / benchmark text); regenerate with the listed "
                                                    "command via scripts/slurm/submit.sh", "total_bytes": tot, "files": rows})
    print(len(rows), "files", tot / 2**30, "GiB")


if __name__ == "__main__":
    main()
