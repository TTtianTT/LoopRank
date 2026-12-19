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
| 87640 / 87642 | screening analysis (CPU) | `results/pilot_v3/analysis/{screen,selection,lrsweep}.json`, `screen_table.csv` |

The Stage 18 queue (`scripts/slurm/v3_s18_queue.sh`, login-node loop) only calls the guarded submitter with `--wait-slot`; no computation runs outside Slurm.
