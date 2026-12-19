# Pilot v3 run log

All times are local (UTC+8) on 2026-12-19 unless noted. GPU-hours = allocated GPUs × elapsed (sacct); every job,
including failed/cancelled ones, is listed in `jobs.csv` / `submissions.tsv`.

## Audit (login node: git, file inspection, downloads only)

| time | action | result |
|---|---|---|
| 21:40 | branch `cc/pilot-v3` from `01d8754` | ok |
| 21:41 | cluster check | B300q node02 idle (8 GPUs), node01/03 partly used; B200q node04 2 free; no GPU QOS limit (`sacctmgr show qos` empty) ⇒ the project submitter enforces the 2-GPU cap |
| 21:43 | tokenizer download (Llama-2 32K via TinyLlama/TinyLlama_v1.1@ff3c701f) | ok |
| 21:44 | FineWeb-Edu shard download into `data/raw/fineweb_edu` | **failed**: `curl (23)` = `Disk quota exceeded` on /dataset1 after 2.9 GB (the user's /dataset1 quota is full); partial files deleted, /dataset1 writable again |
| 21:50 | v3 large-file storage moved to `/export/home4/zailong/looprank_v3` (symlinks `data/raw/{fineweb_edu,lambada,blimp}`, `cache/pilot_v3`) | ok |
| 21:51 | FineWeb-Edu `sample/10BT/000_00000.parquet`, `001_00000.parquet` | ok, sha256 = HF LFS oids (`b1ba7b2c…`, `3fcf2dc6…`) |
| 21:53 | LAMBADA (EleutherAI/lambada_openai, en, 5153 items), BLiMP (nyu-mll/blimp@877fba08, 67 subsets) | ok |
| 21:55 | `scripts/slurm/submit.sh`: `--pilot v3` (prefix `l3-`, 20 GPU-h, B300q); `--wait-slot` releases the lock while waiting | ok (`bash -n`, `--status`) |

## v2 erratum (job count)

`PILOT_V2_REPORT.md` says 45 Slurm jobs (17 GPU, 28 CPU). That number is the `budget.json` snapshot written by job
87431 (`l2-an-final`, 17:25). Four CPU-only jobs followed (87432 `figs`, 87433 `figs`, 87434 `mc-table`,
87435 `budget`): final total 49 jobs (17 GPU + 32 CPU), GPU-hours unchanged at 5.5494. `jobs.csv` lists 87435 as
RUNNING because it recorded itself; sacct: COMPLETED in 3 s. The v2 report is left unchanged.

## Stage 14–15 (Slurm)

| job | what | result |
|---|---|---|
| 87587 | data prep debug (CPU, 40k docs) | ok (2.4M tok/s tokenization; 13-gram audit works) |
| 87590 | data prep full (CPU, 32 cores) | ok, 31 min. 1,455,000 FineWeb-Edu docs, 1.723B tokens; 7,799 exact duplicates dropped; train3 = 1,442,414 docs / 1,708,930,819 tokens; dev3 959 docs / 0.986M valid tokens, confirm3 1,841 / 1.946M, stat3 1,890 / 1.966M, cross3 (C4) 1,930 / 1.001M. Near-duplicate rule (≥ 50 % of 13-grams in train3) removed 19 / 43 / 35 / 1 eval docs. dev3 ends 1.4 % below its 1.0M target because the removal happened after selection (rule fixed in advance; not topped up) |
| 87597 | CPU unit tests | 8 failed: loss upcast fp64 logits to fp32 (FD tests); fixed |
| 87599 | CPU unit tests | **60/60 passed** |
| 87600 | GPU audit | **failed**: cuDNN SDPA "No valid execution plans built" on B300 → cuDNN SDPA disabled globally (Flash used) |
| 87601 | GPU audit | B0-vs-A2 gradient not bitwise equal on GPU (flash backward nondeterministic) + label `.view` bug in overfit → check changed to "within rerun noise", `.reshape` |
| 87604 | GPU audit | **all checks pass** (resume check ran against the debug-prep train3/dev3, which existed at the time; it is a code check) |
| 87606 | smoke A4/B64/C64 × eager/compile, 40 steps | compile 2.33–2.36× faster, equivalent (rel 0.007): **compile for all**. A4 715k tok/s (428 TFLOPs), 53 GB peak |
| 87610 | smoke analysis (CPU) | `results/pilot_v3/smoke/smoke_analysis.json` |

## Stage 15–17 (screening scale)

| job | what | result |
|---|---|---|
| 87619 / 87620 | LR sweep A4 / B64 × {3e-4, 6e-4, 1e-3, 2e-3}, 50M tok, seed 100 | lr* = 1e-3; **A4 @ 2e-3 stuck on the unigram plateau (loss ≈ 7.4)**, B64 @ 2e-3 fine (R2) |
| 87621 / 87622 | screening, 16 runs × 100M tok, seed 0 (two chains of 8) | all COMPLETED, no divergence / plateau; 124–166 s per run |
| 87637 | Stage 17 screen | **FAILED**: checkpoints contained duplicate `stack_fn._orig_mod.*` keys (compiled alias registered as a submodule) → strict load failed in `v3_posthoc.py` |
| 87638 / 87639 | CPU tests (61/61) + checkpoint key check | fix: `stack_fn` kept out of `_modules`; old checkpoints load (duplicates identical, filtered) |
| 87641 | Stage 17 screen (P1, P2 LR check, P2, P1@75M, P5) | P1 3.7776, P2 3.7096 (lr 3e-3, grid edge), P5 3.6067 vs A4 3.5884 / B64 3.5424 (dev3) |
| 87640 / 87645 | screening analysis (CPU) | `results/pilot_v3/analysis/{screen,selection,lrsweep}.json`, `screen_table.csv` |

The Stage 18 queue (`scripts/slurm/v3_s18_queue.sh`, login-node loop) only calls the guarded submitter with `--wait-slot`; no computation runs outside Slurm.

## Stage 18 (1B tokens, 3 seeds) and Stage 17 at 1B

All jobs were submitted by `scripts/slurm/v3_s18_queue.sh` through `submit_v3.sh --wait-slot` (cap 2 GPUs, account-wide).
Each lane is one single-GPU chain job (`v3_train.py --skip-done --continue-on-error`).

| job | what | wall | result |
|---|---|---|---|
| 87643 / 87672 / 87690 | L1-s{0,1,2}: A4, B64, C64, D64 (15,360 steps each) | 1:37 | all COMPLETED, no divergence / plateau |
| 87644 / 87674 / 87692 | L2-s{0,1,2}: A3-FM (19,417 steps), A3, A2, B16, B256 | 1:49 | all COMPLETED |
| 87689 / 87704 / 87706 | Stage 17 on A4-s{0,1,2}: P1 (PCA), P2 (learned frame, lr 3e-3 fixed by R3), P1 on the 75 % checkpoint, P5 (B64 from the A4 75 % checkpoint) | 0:10 | all COMPLETED |
| 87705 | LR robustness: A4 and B64 at lr 6e-4, seed 0 | 0:49 | COMPLETED |
| 87669 | Stage 19/20 script test on screening checkpoints (dev3) + downstream test + throughput bench | 0:05 | COMPLETED (`results/pilot_v3/screen/interventions`, `confirm/efficiency.json`) |
| 87677 / 87678 | figures 2, 3, 5 from partial data (CPU) | 0:00 | 87677 failed (ragged arrays from running runs); fixed with a COMPLETED-only filter |

dev3 finals (nats; seed 0 / 1 / 2): A4 3.0564 / 3.0618 / 3.0578; A3 3.0700 / 3.0751 / 3.0697; A3-FM 3.0439 / 3.0473 / 3.0460;
A2 3.0907 / 3.0928 / 3.0920; B16 3.0647 / 3.0691 / 3.0682; B64 3.0502 / 3.0577 / 3.0538; B256 3.0412 / 3.0453 / 3.0440;
C64 3.0534 / 3.0537 / 3.0544; D64 3.0536 / 3.0593 / 3.0587; P5-B64 3.0710 / 3.0763 / 3.0727; A4 lr 6e-4 3.0817; B64 lr 6e-4 3.0733.
Stage 17 (dev3, s0 / s1 / s2): P1 3.3913 / 3.3740 / 3.3620, P2 3.2497 / 3.2451 / 3.2432 (KL to A4 0.195 / 0.185 / 0.186),
P1 on the 75 % checkpoint 3.5361 / 3.5098 / 3.5125. dev3 was used for selection: these are not confirmatory.

GPU-h after Stage 18: 12.84 / 20 (sacct, all `l3-` jobs incl. failed). Disk: 45 GB / 60 GB under `/export/home4/zailong/looprank_v3`.

## Confirmation freeze and Stage 19–20 (confirm3 / cross3)

| job | what | result |
|---|---|---|
| 87709 | budget (CPU) | 12.84 GPU-h after Stage 18 |
| — | R4 appended to the plan (no rule changes; interpretation details fixed), analysis adds R_depth / Gap3 / dev3 table / `--test`; commit `84d2417` pushed | |
| 87710 | `v3_freeze.py` + `v3_analyze_confirm.py --test` (CPU) | 38 models frozen, no problems. Code-path test on dev3 found two reporting bugs (F counted exploratory B256; E label for < 3 seeds), fixed before any confirmation data |
| — | **freeze commit `06269ac` pushed** (`configs/pilot_v3/confirm.json`) before any confirm3 / cross3 evaluation | |
| 87711 | `freeze --verify` (44 files, no mismatch) + `v3_confirm_eval.py` (38 models × confirm3 + cross3) + dev3 reproduction check (B64-s0 3.0502, P1 3.3913, P2 3.2497: identical to training-time values) + downstream (27 models) | COMPLETED, 17 min |
| 87712 | `freeze --verify` + Stage 19 interventions, B16/B64/B256/C64/D64 × 3 seeds on confirm3 (stats from stat3), structure on confirm3 + cross3 | COMPLETED, 19 min |
| 87717 | `v3_analyze_confirm.py` + figures 2–10 + budget (CPU) | COMPLETED |
| 87718 | figures re-rendered after layout fixes (label collisions, clipped titles, log-axis minor ticks) | COMPLETED |

Final GPU-h: 13.44 / 20 (all `l3-` jobs, sacct, failed included). Peak account-wide concurrent GPUs: 2. Disk 47.8 / 60 GB.
