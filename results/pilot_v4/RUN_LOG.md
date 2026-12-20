# Pilot v4 run log

All times local (UTC+8), 2026-12-20 unless noted. GPU-hours = allocated GPUs × elapsed (sacct); every job, including
failed / cancelled ones, is listed in `jobs.csv` / `submissions.tsv`. All computation runs through
`scripts/slurm/submit_v4.sh` → sbatch → srun (B300q).

## Audit (login node: git, file inspection, downloads, Slurm management only)

| time | action | result |
|---|---|---|
| 11:34 | branch `cc/pilot-v4` from `170ebaf` | ok |
| 11:34 | cluster check | B300q node02 idle (8 GPUs), node01/03 partly used; account has no running/pending jobs; `normal` QOS has no GPU limit ⇒ the project submitter enforces the account-wide 2-GPU cap |
| 11:35 | `/export/home4/zailong/looprank_v4/{raw,cache}`; symlinks `cache/pilot_v4`, `data/raw/fineweb_edu_v4`, `data/raw/c4_v4` (/dataset1 quota full, as in v3) | ok |
| 11:35 | download FineWeb-Edu `sample/10BT/{002,003,004}_00000.parquet`, C4 `en/c4-validation.00001-of-00008.json.gz` | ok; sizes equal HF `x-linked-size`; sha256 checked against the LFS oids inside the prep job |
| 11:37 | `scripts/slurm/submit.sh --pilot v4` (prefix `l4-`, 25 GPU-h, ledger `results/pilot_v4/submissions.tsv`), `submit_v4.sh` | ok (`--status`: 0 GPU-h, 0 account GPUs) |

## Stage 21 (audit, D2 fix, B ≡ Bu)

| job | what | result |
|---|---|---|
| 87777 | data prep debug (CPU, 20k docs per new shard) | see below |
| 87778 | CPU tests (`tests/test_v4.py` + `tests/test_v3.py`) | 108/109: one test bug (hook detached both boundaries, cutting the gradient path of boundary 1); test fixed |
| 87779 | CPU tests | **109/109 passed** — D2 erratum confirmed (v3 `D2` = P(y − b), not P y); fp64 B ≡ Bu (forward, backbone and Ũ gradients); Euclidean U-gradient differs, tangent component equal; S audit items A–N, P; channel-permutation symmetry under AdamW; rotation is not a training symmetry; per-call gradients sum to the total |
| 87780 | GPU audit (`scripts/v4_gpu_audit.py`) | **all checks pass**, 3 min 22 s. bf16 S512 ≡ A4 and S0 ≡ A2 bitwise (forward); gradients within flash-backward rerun noise; compile ≡ eager; overfit; resume. B ≡ Bu on v3 B16/B64/B256-s0: fp64 logits rel ≈ 7e-16, fp32 ≈ 4e-7 (ΔNLL 0), bf16 dev3-full |ΔNLL| ≤ 2.9e-5; Euclidean dL/dU differs 23–44 %, tangent part 1e-15; B256 vs Bu256 time and peak memory equal. v4 code reproduces v3 dev3 NLL of B16/B64/B256/A4/A3-FM-s0 exactly |
