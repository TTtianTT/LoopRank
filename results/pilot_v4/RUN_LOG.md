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

## Stage 23 (1B validation, seeds 0–2, v3 protocol: train3, window order tag 3; selection on dev4)

| job | what | result |
|---|---|---|
| 87809 | lane A: S256-s0, D256-s0, S256-s1, D256-s1 (1B each) | all COMPLETED, ~24 min per run |
| 87810 (part 2) | lane B: S256-s2, D256-s2, S128-s0, S384-s0 | all COMPLETED |
| 87958 | s23-evalA: dev4 / confirm3 / cross3 | **covered only S256-s0, S256-s2, D256-s0** (see "queue stall") |
| 87959 | an-s23 (CPU) | S256 had 2 dev4 seeds ⇒ the analysis (correctly) wrote no `primary`; the queue waited |
| 87960 | Stage 24 A4-s3 (3B; does not depend on the selection) | COMPLETED, 4,317 s wall, 706k tok/s, dev4 final 2.9574 |
| 88246 | s23-evalA2: all 8 Stage 23 runs (5 new, 3 skipped as already done) | ok |
| 88247 | an-s23b (CPU) | `analysis/s23.json`, `s23_selection.json`: **S256 vs B256 dev4 +0.81 % > +0.5 % ⇒ primary = B256, secondary = S256, FLOPs-matched baseline = A3-FM-B256 (58,172 steps)** |

**Queue stall (2026-12-20 14:42 → 2026-12-21 02:27, 11 h 45 min wall, 0 GPU-h).** `v4_s24_queue.sh` built the evalA name list
before `--wait-slot` blocked for a GPU slot, so evalA (started 14:41) evaluated only the runs finished at 13:57. The
selection then had 2 of 3 S256 seeds and wrote no `primary`; the queue's `until … primary` loop waited with no job in the
queue. Fixed by `scripts/slurm/v4_s24_resume.sh` (evaluates every Stage 23 run, fails loudly if the selection is missing,
then submits the remaining Stage 24 runs in the original order; A4-s3 not resubmitted). The rule, thresholds and data were
not changed; the selection used all 3 seeds as pre-registered. Wall-clock loss only.

dev4, 1B tokens, seed-averaged per-document NLL, paired document bootstrap (B = 2000); per-seed Δ NLL in nats
(Exploratory: selection set). B256, A4, A3-FM, A3, A2 are the v3 Stage 18 runs re-evaluated by v4 code (identical train3
window order; v4 code reproduces their v3 dev3 NLL exactly, job 87780):

| pair | dev4 relPPL [95 % CI] | x better | per-seed Δ NLL |
|---|---|---|---|
| S256 vs B256 | +0.81 % [+0.70, +0.91] | 0/3 | +0.0089, +0.0111, +0.0041 |
| S256 vs D256 | +0.02 % [−0.07, +0.11] | 1/3 | −0.0012, +0.0011, +0.0008 |
| S256 vs A4 | −0.80 % [−0.91, −0.70] | 3/3 | −0.0083, −0.0070, −0.0089 |
| S256 vs A3-FM | +0.47 % [+0.37, +0.58] | 0/3 | +0.0048, +0.0073, +0.0021 |
| D256 vs B256 | +0.78 % [+0.69, +0.87] | 0/3 | +0.0101, +0.0100, +0.0033 |
| B256 vs A4 | −1.59 % [−1.69, −1.49] | 3/3 | −0.0172, −0.0181, −0.0129 |
| B256 vs A3-FM | −0.33 % [−0.44, −0.22] | 3/3 | −0.0041, −0.0038, −0.0020 |
| S128 vs S256 (seed 0) | +0.22 % [+0.05, +0.40] | 0/1 | +0.0022 |
| S384 vs S256 (seed 0) | +0.19 % [+0.03, +0.36] | 0/1 | +0.0019 |

dev4 NLL (seed mean): A2 3.0988, A3 3.0784, A4 3.0662, D64 3.0642, B64 3.0601, C64 3.0598, S128 3.0583 (1 seed),
S256 3.0581, S384 3.0580 (1 seed), D256 3.0579, A3-FM 3.0534, B256 3.0501. confirm3 and cross3 (historical recheck) give
the same signs: S256 vs B256 +0.82 % / +0.83 %, S256 vs A4 −0.77 % / −0.66 %, S256 vs A3-FM +0.50 % / +0.36 %,
S256 vs D256 +0.08 % / +0.13 %.

## Stage 24 (3B, train4, tag 4, seeds 3–5) — complete (12/12 COMPLETED, 0 retries, 0 divergences)

Each run on one B300; 3B runs = 45,776 steps (2,999,975,936 tokens, 0.709 epoch of train4); A3-FM-B256 = 58,172 steps
(3,812,360,192 tokens, 0.902 epoch). No window repeated. dev4 / dev3 = final checkpoint, from `analysis/s24.json` (job 88376;
dev4 is the selection set ⇒ Exploratory).

| job | run | wall s | train s | train tok/s | dev4 final | dev3 final |
|---|---|---|---|---|---|---|
| 87960 | A4-s3 | 4,317 | 4,249 | 706,116 | 2.9574 | 2.9531 |
| 88248 | B256-s3 | 4,456 | 4,412 | 679,991 | 2.9466 | 2.9411 |
| 88249 | A3-FM-B256-s3 | 4,431 | 4,389 | 868,613 | 2.9526 | 2.9478 |
| 88282 | A4-s4 | 4,319 | 4,249 | 706,084 | 2.9546 | 2.9480 |
| 88287 | B256-s4 | 4,440 | 4,410 | 680,342 | 2.9480 | 2.9425 |
| 88318 | A3-FM-B256-s4 | 4,438 | 4,372 | 872,037 | 2.9582 | 2.9522 |
| 88319 | A4-s5 | 4,299 | 4,265 | 703,370 | 2.9587 | 2.9523 |
| 88334 | B256-s5 | 4,456 | 4,426 | 677,754 | 2.9452 | 2.9403 |
| 88335 | A3-FM-B256-s5 | 4,426 | 4,373 | 871,764 | 2.9486 | 2.9427 |
| 88340 | S256-s3 (secondary; room 19.65 ≤ 25) | 4,325 | 4,282 | 700,524 | 2.9454 | 2.9402 |
| 88341 | S256-s4 (room 20.88) | 4,324 | 4,274 | 701,933 | 2.9485 | 2.9432 |
| 88355 | S256-s5 (room 22.09) | 4,327 | 4,296 | 698,304 | 2.9462 | 2.9393 |

Extra 1B seeds (PLAN R5; Stage 23 protocol; all four passed the room rule):
88356 S128-s1, 88366 S384-s1, 88372 S128-s2, 88374 S384-s2 (each ≈ 1,450 s wall).

## Confirmation freeze and confirmation evaluation

| job | what | result |
|---|---|---|
| 88375 | `v4_freeze.py` (CPU) → `configs/pilot_v4/confirm.json` | 30 models (12 × 3B, 18 × 1B), 9 mech ckpts, 0 problems; **committed and pushed as f379a3c before any confirm4 / cross4 evaluation** |
| 88376 | `v4_analyze_s24.py` (CPU; dev4 descriptive only) | `analysis/s24.json` |
| 88377 | confirm-eval (GPU, `v4_confirm_queue.sh`): `v4_freeze.py --verify` (43 files, 0 mismatches) → `v4_eval.py --freeze` confirm4 + cross4 on 12 × 3B (→ `confirm/`, 51 s) and 18 × 1B (→ `confirm1b/`, 62 s) | COMPLETED, 2:01 |
| 88378 | an-confirm (CPU): `v4_analyze_s24.py --confirm` → `analysis/confirm.json` | **C ESTABLISHED; D STRONG; B: S256 vs B256 at 3B +0.020 % [−0.047, +0.088], equivalent at ±0.5 % and ±1 % (TOST); E.1 ESTABLISHED** |

## Stage 25 mechanism, extra-seed evaluation, figures, budget

| job | what | result |
|---|---|---|
| 88379 | mech-A (GPU): `v4_freeze.py --verify` → `v4_mechanism.py all` on A4/B256/S256 seeds 3–4 3B finals (confirm4; stat4) | COMPLETED, 11:14 |
| 88383 | mech-B (GPU): verify → `all` on seed 5 finals → `grads` on the 9 model_tok1000M checkpoints (→ `mech_1b/`) | COMPLETED, 6:36 |
| 88384 | s23x-eval (GPU): S128-s1/s2, S384-s1/s2 on dev4, confirm3, cross3 (→ `s23_eval/`) | COMPLETED, 0:37 |
| 88385 | an-s23c (CPU): `v4_analyze_s23.py` with the extra seeds; `s23_selection.json` unchanged (verified by diff) | E.2 (dev4, 3 seeds): S128 vs S256 +0.16 %, S384 vs S256 +0.20 % (0/3 each) |
| 88380, 88381, 88388 | figures (CPU): fig04–07, fig10, fig11; fig05 (mixed-phase points removed), fig06/07 (final-checkpoint panel), fig11 (independent axes) | ok, inspected |
| 88386 | an-mech (CPU): `v4_analyze_mech.py` → `analysis/mech.json`; fig02, fig03, fig08, fig09, fig10; `v4_budget.py` | consumed 20.89 GPU-h, disk 26.9 GB |
