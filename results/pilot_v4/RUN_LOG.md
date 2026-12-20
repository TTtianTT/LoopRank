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

## Data (Stage 24 prerequisite)

| job | what | result |
|---|---|---|
| 87777 | prep debug (20k docs per new shard) | dedup / split / tokenisation ok; the single-process 13-gram scan was too slow (cancelled at 23 min) → parallelised (16 procs) |
| 87808 | full prep (CPU 32, 1620 s) | train4 = 4,228,446,362 tokens (64,520 steps/epoch ≥ 58,172); dev4 973,863 / confirm4 1,911,513 / stat4 1,926,063 / cross4 1,000,116 valid tokens; manifest `manifests/pilot_v4/data_manifest.json` (PLAN R4) |

## Stage 22 (100M screening, seed 0, v3 protocol; exploratory)

| job | what | result |
|---|---|---|
| 87785 | lane 1: S16 … S448 (9 runs, 1389 s) | all COMPLETED |
| 87786 | lane 2: D256, D2c-64, D2c-256, D1-256, D2-256, S256-first, S256-interleave, Bu256, B256 (9 runs, 1420 s) | all COMPLETED |
| 87810 (part 1) | dev4 evaluation: 18 new screening finals, 16 reused v3 screening finals, 27 reused v3 Stage 18 finals | 138 s |
| 87859 | `scripts/v4_analyze_screen.py` (CPU) | `analysis/screen.json`, `screen_table.csv` |

dev4 relPPL vs A4 at 100M tokens (single seed; doc-bootstrap CIs ±0.2 % do **not** include training noise — the
B256 rerun with v4 code differs from the v3 B256 run by +0.24 % [+0.09, +0.38], S256-first vs S256 by −0.13 %,
S256-interleave vs S256 by +0.31 % — these are the same function / same architecture up to an init draw):
- S_r: S16 −2.54, S32 −2.94, S64 −3.02, S128 −3.56, S192 −4.19, S256 −3.89, S320 −3.99, S384 −3.19, S448 −3.20 %
  (A2 −2.22, A3 −3.47 %). Interior optimum around r = 192–320; endpoints worse. At 100M A4 is the worst A model.
- learned vs fixed: B256 −4.59, D256 −3.86, S256 −3.89 % ⇒ S256 vs B256 +0.73 %, S256 vs D256 −0.04 %, D256 vs B256 +0.77 %;
  r = 64: B64 −4.36, D64 −3.27, S64 −3.02 %.
- B ≡ Bu: Bu256 vs B256 +0.01 % [−0.15, +0.16].
- D2 erratum: D2_correct (x = P y) −64 +14.26 %, −256 +7.04 % vs A4; D2_legacy (P(y − b)) −64 +7.12 %, −256 +0.61 %;
  D1 (b + P y) −64 −1.40 %, −256 −1.79 %. Removing the anchor entirely (D2c) is worse than the legacy variant.
